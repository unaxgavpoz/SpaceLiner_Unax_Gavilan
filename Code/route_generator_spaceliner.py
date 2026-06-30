"""
SPACELINER MISSION DESIGN & MULTI-OBJECTIVE OPTIMIZER
Arquitectura V4: Autocorrección adaptativa de Rutas, Límites Estrictos y Escaneo Multi-Tensión.
Generación de curvas orbitales naturales, y evasión pasiva EPD con adaptación de Vuelo.
"""

import numpy as np
import pandas as pd
import math
import os
import warnings
import plotly.graph_objects as go
import scipy.ndimage as ndimage
from plotly.subplots import make_subplots
from pyproj import Geod
from typing import Tuple, List, Dict, Any
import flight_physics

# --- Punto 1: análisis de cobertura de aborto de la cápsula de rescate ---
try:
    from abort_analysis import (
        AbortCoverageAnalyzer, CapsuleParams,
        load_horizontal_landing_spaceports, abort_safety_verdict, load_abort_landing_sites
    )
    HAS_ABORT = True
except Exception:
    HAS_ABORT = False
    warnings.warn("abort_analysis no disponible: se omite el análisis de aborto.")

try:
    import rasterio
    HAS_GEO_LIBS = True
except ImportError:
    HAS_GEO_LIBS = False
    warnings.warn("Faltan las librerías 'rasterio'. La integración poblacional usará 0.0 constante.")

# ==========================================
# 0. CONSTANTES FÍSICAS & DATOS LITERATURA
# ==========================================
R_EARTH_KM = 6371.0
V_EQ_MPS = 465.1               
G0 = 9.80665                   

SL_NOSE_RADIUS_M = 0.205       

# NUEVOS LÍMITES ESTRICTOS APLICADOS
MAX_DYN_PRESSURE_KPA = 40.0
MAX_HEAT_FLUX_MW_M2 = 2.0
MAX_G_LOAD = 2.5
# --- Calibracion del PERFIL DE VELOCIDAD (solo afecta tiempo de vuelo, no la traza) ---
GLIDE_END_FRAC = 0.35      # V al final del planeo = GLIDE_END_FRAC * V_MECO
DESCENT_FRAC = 0.07        # fraccion del alcance dedicada al descenso
V_TERMINAL_MPS = 340.0     # velocidad al final del descenso (~Mach 1.1; DLR corta a 10 km)
DESCENT_DECEL_EXP = 1.3    # forma de la deceleracion en descenso (menor = mantiene mas velocidad)
GLIDE_END_FRAC = 0.35   # V al final del planeo = frac * V_MECO (calibra tiempo de vuelo)
GLIDE_DECEL_EXP = 1.8   # forma de deceleracion del planeo (calibra tiempo de vuelo)

ACOUSTIC_CUTOFF_KM = 80.0      
SPEED_OF_SOUND_MPS = 310.0      

REFERENCE_P_MAX_PA = 50.0       
K_RESPONSE = 0.2                
P_CRIT_PA = 15.0
OVERLAP_CORRECTION = 0.95              

# --- EPD: metodologia DLR (Carlson + ANSI). La fisica del boom (sobrepresion,
#     ancho lateral, molestia) vive en flight_physics y es la unica fuente de
#     verdad, compartida con el script de validacion. ---
DESCENT_ONLY_EPD = True   # el boom solo se contabiliza en descenso (post-MECO), como el DLR
N_LAT_STEPS      = 5      # discretizacion lateral del carpet (el DLR usa 5 pasos)

K_CHAPMAN = 20254.4 * math.sqrt(1.0/1.225) * ((1.0/SL_NOSE_RADIUS_M)**0.5) * 0.01

def get_db_path(filename):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    db_path = os.path.abspath(os.path.join(base_dir, "..", "Database", filename))
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"CRITICAL ERROR: Database file '{filename}' not found.\nExpected path: {db_path}")
    return db_path

# ==========================================
# 1. MOTOR MATEMÁTICO 3D (CARTESIANO)
# ==========================================
class CartesianGeometry:
    @staticmethod
    def get_3d_pos(lat: float, lon: float) -> np.ndarray:
        """Convierte Lat/Lon a Vector 3D unitario."""
        r_lat, r_lon = math.radians(lat), math.radians(lon)
        return np.array([
            math.cos(r_lat) * math.cos(r_lon),
            math.cos(r_lat) * math.sin(r_lon),
            math.sin(r_lat)
        ])

    @staticmethod
    def get_3d_tangent(lat: float, lon: float, azimuth_deg: float) -> np.ndarray:
        """Obtiene el vector tangente en 3D para un azimut dado."""
        r_lat, r_lon, r_az = math.radians(lat), math.radians(lon), math.radians(azimuth_deg)
        N = np.array([-math.sin(r_lat)*math.cos(r_lon), -math.sin(r_lat)*math.sin(r_lon), math.cos(r_lat)])
        E = np.array([-math.sin(r_lon), math.cos(r_lon), 0.0])
        return N * math.cos(r_az) + E * math.sin(r_az)

    @staticmethod
    def clamp_azimuth(current_az, amin, amax):
        current_az, amin, amax = current_az % 360, amin % 360, amax % 360
        if amin <= amax:
            if amin <= current_az <= amax: return current_az
        else: 
            if current_az >= amin or current_az <= amax: return current_az
        d_min = min((current_az - amin) % 360, (amin - current_az) % 360)
        d_max = min((current_az - amax) % 360, (amax - current_az) % 360)
        return amin if d_min < d_max else amax

    @staticmethod
    def generate_3d_bezier(ori_lat, ori_lon, ori_az, des_lat, des_lon, des_az, mid_lat, mid_lon, tension_factor=0.35, num_points=100) -> Tuple[List[float], List[float]]:
        """Genera una curva suave en 3D respetando tangencias y atraída por el imán (mid)."""
        P0 = CartesianGeometry.get_3d_pos(ori_lat, ori_lon)
        P4 = CartesianGeometry.get_3d_pos(des_lat, des_lon)
        
        # Distancia 3D en línea recta (Cuerda)
        D_3d = np.linalg.norm(P4 - P0)
        actual_tension = D_3d * tension_factor
        
        # Vectores de Control forzados por el Espaciopuerto
        T0 = CartesianGeometry.get_3d_tangent(ori_lat, ori_lon, ori_az)
        P1 = P0 + T0 * actual_tension

        # El vector de llegada DEBE mirar hacia atrás para que la curva tire desde el interior.
        T4_backward = CartesianGeometry.get_3d_tangent(des_lat, des_lon, (des_az + 180.0) % 360.0) 
        P3 = P4 + T4_backward * actual_tension

        # Punto "Imán" que tira de la trayectoria hacia el océano
        P2 = CartesianGeometry.get_3d_pos(mid_lat, mid_lon)

        nodes = [P0, P1, P2, P3, P4]
        n = len(nodes) - 1
        t_vals = np.linspace(0, 1, num_points)

        lats, lons = [], []
        for t in t_vals:
            pt = np.zeros(3)
            for i, node in enumerate(nodes):
                binom = math.comb(n, i) * (1 - t)**(n - i) * t**i
                pt += node * binom
            
            # Normalizar para pegarlo a la superficie de la Tierra
            pt /= np.linalg.norm(pt)
            lats.append(math.degrees(math.asin(pt[2])))
            lons.append(math.degrees(math.atan2(pt[1], pt[0])))

        return lats, lons

    @staticmethod
    def generate_3d_double_bezier(ori_lat, ori_lon, ori_az,
                                  des_lat, des_lon, des_az,
                                  mid_lat, mid_lon,
                                  t_split=0.5,
                                  tension_factor=0.35,
                                  num_points=100) -> Tuple[List[float], List[float]]:
        """
        Curva compuesta por DOS segmentos Bézier cúbicos unidos C1-continuamente
        en el imán (mid_lat, mid_lon).

        El parámetro `t_split` ∈ (0, 1) controla en qué FRACCIÓN del recorrido
        paramétrico global cae el imán — es decir, dónde se sitúa el "punto de
        cambio de dirección" de la trayectoria:
            - t_split = 0.50 → imán en el centro paramétrico (clásico).
            - t_split = 0.30 → imán al 30% del trayecto (giro temprano, curvatura
                               concentrada en la primera parte de la ruta).
            - t_split = 0.70 → imán al 70% del trayecto (giro tardío, ruta casi
                               recta al inicio y curvatura concentrada al final).
            - t_split = 0.85 → imán al 85% (giro muy tardío). Útil cuando el
                               imán está "más allá" del trayecto natural y la
                               curva debe alcanzarlo cerca del aterrizaje.

        Continuidad C1 PARAMÉTRICA en el imán garantizada gracias al escalado
        de tensiones por segmento (tens_seg1 = base·t_split, tens_seg2 =
        base·(1−t_split)). Esto evita "rebotes" o cambios bruscos de heading en
        la unión, manteniendo la curva visualmente suave y respetable por el
        filtro MAX_HEADING_DEG aguas abajo.
        """
        P0    = CartesianGeometry.get_3d_pos(ori_lat, ori_lon)
        P_end = CartesianGeometry.get_3d_pos(des_lat, des_lon)
        P_mid = CartesianGeometry.get_3d_pos(mid_lat, mid_lon)

        # Cuerda 3D origen→destino y tensión base
        D_3d = np.linalg.norm(P_end - P0)
        base_tens = D_3d * tension_factor

        # Tensiones por segmento — escaladas con t_split para C1 paramétrico
        tens_seg1 = base_tens * t_split
        tens_seg2 = base_tens * (1.0 - t_split)

        # Tangentes en los extremos
        T_origen        = CartesianGeometry.get_3d_tangent(ori_lat, ori_lon, ori_az)
        T_destino_back  = CartesianGeometry.get_3d_tangent(des_lat, des_lon, (des_az + 180.0) % 360.0)

        # Tangente en el imán: dirección del rumbo geodésico hacia el destino
        # (esto da continuidad natural con el GC y minimiza giros bruscos)
        _geod = Geod(ellps='WGS84')
        az_mid_to_des, _, _ = _geod.inv(mid_lon, mid_lat, des_lon, des_lat)
        T_mid = CartesianGeometry.get_3d_tangent(mid_lat, mid_lon, az_mid_to_des)

        # Segmento 1: P0 → P_mid (Bézier cúbica)
        Q0 = P0
        Q1 = P0    + T_origen * tens_seg1
        Q2 = P_mid - T_mid    * tens_seg1
        Q3 = P_mid
        # Segmento 2: P_mid → P_end (Bézier cúbica)
        R0 = P_mid
        R1 = P_mid + T_mid           * tens_seg2
        R2 = P_end + T_destino_back  * tens_seg2
        R3 = P_end

        lats, lons = [], []
        t_vals = np.linspace(0.0, 1.0, num_points)
        for t in t_vals:
            if t <= t_split:
                s = (t / t_split) if t_split > 1e-9 else 0.0
                pt = ((1-s)**3 * Q0 + 3*(1-s)**2 * s * Q1 +
                      3*(1-s) * s**2 * Q2 + s**3 * Q3)
            else:
                s = ((t - t_split) / (1.0 - t_split)) if t_split < 1.0 - 1e-9 else 0.0
                pt = ((1-s)**3 * R0 + 3*(1-s)**2 * s * R1 +
                      3*(1-s) * s**2 * R2 + s**3 * R3)
            pt /= np.linalg.norm(pt)
            lats.append(math.degrees(math.asin(pt[2])))
            lons.append(math.degrees(math.atan2(pt[1], pt[0])))
        return lats, lons

# ==========================================
# 2. INTEGRADOR ACÚSTICO Y DE POBLACIÓN (Optimizador)
# ==========================================
class PopulationIntegrator:
    # Cache a nivel de modulo: el raster downsampled se construye/carga UNA vez por proceso.
    _MEM_CACHE = {}

    def __init__(self, gpw_tif_path: str = None, downsample_deg: float = 0.05):
        if gpw_tif_path is None: gpw_tif_path = get_db_path("GHS_POP_E2030_GLOBE_R2023A_4326_30ss_V1_0.tif")
        self.geod = Geod(ellps='WGS84')
        self.cache = {}
        self.raster_available = False
        self.mem = None
        try:
            self.src = rasterio.open(gpw_tif_path)
            self.nodata = self.src.nodata if self.src.nodata is not None else -200
            self.raster_available = True
        except Exception as e:
            warnings.warn(f"CRITICAL ERROR: Failed to open raster dataset. Details: {e}")
            return
        # Raster en memoria (downsampled) para muestreo ultrarrapido (clave de rendimiento)
        try:
            self.mem = self._get_mem_raster(gpw_tif_path, downsample_deg)
        except Exception as e:
            warnings.warn(f"No se pudo preparar el raster en memoria (se usara disco): {e}")
            self.mem = None

    def _get_mem_raster(self, tif_path, ds_deg):
        key = (os.path.abspath(tif_path), round(ds_deg, 4))
        if key in PopulationIntegrator._MEM_CACHE:
            return PopulationIntegrator._MEM_CACHE[key]
        cache_npy = f"{tif_path}.ds{int(round(ds_deg*1000))}.npy"
        cache_meta = cache_npy + ".meta.npy"
        if os.path.exists(cache_npy) and os.path.exists(cache_meta):
            arr = np.load(cache_npy)
            # Validar el cache: si esta vacio/corrupto (todo 0 o NaN) NO lo usamos
            # (un cache malo de una ejecucion previa causaria densidad 0 -> EPD 0
            #  de forma persistente). En ese caso se reconstruye desde el .tif.
            if np.nansum(arr) > 0:
                left, top, px, py = np.load(cache_meta).tolist()
                mem = dict(arr=arr, left=left, top=top, px=px, py=py)
                PopulationIntegrator._MEM_CACHE[key] = mem
                return mem
            else:
                warnings.warn(f"Cache de poblacion vacio/corrupto: se reconstruye ({cache_npy})")
        from rasterio.enums import Resampling
        full_res = abs(self.src.transform.a)
        factor = max(1, int(round(ds_deg / full_res)))
        H, W = self.src.shape
        Hd, Wd = H // factor, W // factor
        arr = self.src.read(1, out_shape=(Hd, Wd), resampling=Resampling.average)
        arr = np.where((arr == self.nodata) | (arr < 0) | np.isnan(arr), np.nan, arr).astype(np.float32)
        b = self.src.bounds
        px = (b.right - b.left) / Wd
        py = (b.top - b.bottom) / Hd
        mem = dict(arr=arr, left=b.left, top=b.top, px=px, py=py)
        try:
            np.save(cache_npy, arr)
            np.save(cache_meta, np.array([b.left, b.top, px, py], dtype=float))
        except Exception:
            pass
        PopulationIntegrator._MEM_CACHE[key] = mem
        return mem

    def _mem_window_mean(self, minx, miny, maxx, maxy):
        m = self.mem
        c0 = int((minx - m['left']) / m['px']); c1 = int((maxx - m['left']) / m['px'])
        r0 = int((m['top'] - maxy) / m['py']); r1 = int((m['top'] - miny) / m['py'])
        arr = m['arr']
        r0 = max(0, r0); c0 = max(0, c0)
        r1 = min(arr.shape[0] - 1, r1); c1 = min(arr.shape[1] - 1, c1)
        if r1 < r0 or c1 < c0: return 0.0
        sub = arr[r0:r1 + 1, c0:c1 + 1]
        if sub.size == 0: return 0.0
        mean = np.nanmean(sub)
        return 0.0 if np.isnan(mean) else float(mean)

    def get_density_and_land(self, lat: float, lon: float) -> Tuple[float, bool]:
        """Densidad poblacional + booleano de tierra firme (ahora desde el raster en memoria)."""
        key = (round(lat, 1), round(lon, 1))
        if key in self.cache: return self.cache[key]
        if not self.raster_available:
            if lat > 0: res = (max(0.0, 50.0 * math.cos(math.radians(lat))), True)
            else: res = (0.0, False)
            self.cache[key] = res; return res
        if self.mem is not None:
            m = self.mem
            c = int((lon - m['left']) / m['px']); r = int((m['top'] - lat) / m['py'])
            if 0 <= r < m['arr'].shape[0] and 0 <= c < m['arr'].shape[1]:
                v = m['arr'][r, c]
                res = (0.0, False) if np.isnan(v) else (float(v), True)
            else:
                res = (0.0, False)
            self.cache[key] = res; return res
        try:
            val = next(self.src.sample([(lon, lat)]))[0]
            if val == self.nodata or val < 0 or np.isnan(val): res = (0.0, False)
            else: res = (float(val), True)
        except Exception:
            res = (0.0, False)
        self.cache[key] = res; return res

    def get_density(self, lat: float, lon: float) -> float:
        return self.get_density_and_land(lat, lon)[0]

    def _mem_point(self, lat, lon):
        """Densidad poblacional [personas/km^2] en un punto, muestreada del raster
        en memoria sin el redondeo a 0.1 grados de get_density (precision lateral)."""
        m = self.mem
        if m is None:
            return self.get_density(lat, lon)
        c = int((lon - m['left']) / m['px']); r = int((m['top'] - lat) / m['py'])
        if 0 <= r < m['arr'].shape[0] and 0 <= c < m['arr'].shape[1]:
            v = m['arr'][r, c]
            return 0.0 if np.isnan(v) else float(v)
        return 0.0

    def calculate_total_exposure(self, trajectory_df: pd.DataFrame) -> tuple:
        """
        EPD segun la metodologia DLR-SART (Callsen et al. 2025). El boom se
        contabiliza SOLO en el descenso (post-MECO). La fisica del boom (Carlson)
        vive en flight_physics y es la misma que valida epd_validation.py:
          * sobrepresion de pico Dp_max(h,M)             -> flight_physics.sonic_boom_overpressure
          * semiancho lateral del carpet d_y,c(h,M)      -> flight_physics.sonic_boom_halfwidth_km
          * fraccion molestada ANSI(Dp)                  -> flight_physics.sonic_boom_annoyance
        La sobrepresion DECAE lateralmente desde el pico (bajo la traza) hasta ~0
        en el borde; se discretiza en N_LAT_STEPS pasos a cada lado (como el DLR).
        Devuelve (epd_molestados, por_segmento_molestados, por_segmento_sobrevolados).
        """
        lats = trajectory_df['Lat'].values
        lons = trajectory_df['Lon'].values
        alts = trajectory_df['Alt_km'].values
        vels = trajectory_df['Vel_mps'].values
        dists = trajectory_df['Distance_km'].values
        meco = float(trajectory_df['Meco_Dist_km'].iloc[0]) if 'Meco_Dist_km' in trajectory_df.columns else 0.0

        total_epd = 0.0
        epd_arr = np.zeros(len(lats))         # molestados (ANSI) por segmento
        carpet_arr = np.zeros(len(lats))      # poblacion sobrevolada por segmento (metrica DLR)

        if not self.raster_available:
            return total_epd, epd_arr, carpet_arr

        for i in range(len(lats) - 1):
            # --- DLR: solo descenso (post-MECO); el ascenso se excluye ---
            if DESCENT_ONLY_EPD and dists[i] <= meco:
                continue

            h_avg = (alts[i] + alts[i + 1]) / 2.0
            v_avg = (vels[i] + vels[i + 1]) / 2.0
            mach = v_avg / SPEED_OF_SOUND_MPS

            dp_max = flight_physics.sonic_boom_overpressure(h_avg, mach)
            d_side = flight_physics.sonic_boom_halfwidth_km(h_avg, mach)   # km, un lado
            if dp_max <= 0.0 or d_side <= 0.0:
                continue

            seg_len = dists[i + 1] - dists[i]
            az = self.geod.inv(lons[i], lats[i], lons[i + 1], lats[i + 1])[0]
            perp = ((az + 90.0) % 360.0, (az - 90.0) % 360.0)

            seg_over = 0.0
            seg_ann = 0.0
            for j in range(N_LAT_STEPS):
                frac = (j + 0.5) / N_LAT_STEPS
                y_m = frac * d_side * 1000.0
                dp = dp_max * (1.0 - frac) ** 2                  # decaimiento lateral pico->borde
                annoy = flight_physics.sonic_boom_annoyance(dp)
                strip = seg_len * (d_side / N_LAT_STEPS)          # km^2 a un lado
                for az_p in perp:
                    plon, plat, _ = self.geod.fwd(lons[i], lats[i], az_p, y_m)
                    over = strip * self._mem_point(plat, plon) * OVERLAP_CORRECTION
                    seg_over += over
                    seg_ann += over * annoy

            total_epd += seg_ann
            epd_arr[i] = seg_ann
            carpet_arr[i] = seg_over

        return total_epd, epd_arr, carpet_arr


# ==========================================
# 3. MOTOR DE CINEMÁTICA Y FÍSICA (AUTOCORRECTIVO)
# ==========================================
class PhysicsEngine:
    def __init__(self, mission_class=1):
        self.mission_class = mission_class
        self.o_f_ratio = 6.0
        self.geod = Geod(ellps='WGS84')
        
        if self.mission_class == 1: 
            self.orbiter_dry_t = 147.6; self.booster_dry_t = 165.1
            self.orbiter_prop_t = 215.0; self.booster_prop_t = 1283.5
            self.isp_vac = 451.0; self.pax = 50
        elif self.mission_class == 2: 
            self.orbiter_dry_t = 212.34; self.booster_dry_t = 165.06
            self.orbiter_prop_t = 325.0; self.booster_prop_t = 1283.5
            self.isp_vac = 449.0; self.pax = 100
        elif self.mission_class == 3: 
            self.orbiter_dry_t = 212.34; self.booster_dry_t = 143.04
            self.orbiter_prop_t = 325.0; self.booster_prop_t = 1100.0
            self.isp_vac = 449.0; self.pax = 100
            
        self.dry_mass_t = self.orbiter_dry_t + self.booster_dry_t
        self.max_prop_t = self.orbiter_prop_t + self.booster_prop_t

    def inject_kinematics(self, lats: list, lons: list) -> pd.DataFrame:
        """
        Aplica la física de vuelo a lo largo del raíl geográfico provisto.
        Versión Adaptativa: Modifica localmente y lo menos posible para sobrevivir a límites.
        """
        _, _, d_arr = self.geod.inv(lons[:-1], lats[:-1], lons[1:], lats[1:])
        final_dists = [0.0] + (np.cumsum(d_arr) / 1000.0).tolist()
        total_dist = final_dists[-1]
        
        # 1. AUTOCORRECCIÓN DE COMBUSTIBLE
        mr2_max = (self.orbiter_prop_t * 0.98 / self.orbiter_dry_t) + 1.0
        dv2_max = math.log(mr2_max) * G0 * self.isp_vac
        mr1_max = (self.booster_prop_t * 0.98 / (self.booster_dry_t + self.orbiter_dry_t + self.orbiter_prop_t)) + 1.0
        dv1_max = math.log(mr1_max) * G0 * self.isp_vac
        
        v_meco_max_fuel = max(100.0, (dv1_max - 800.0) + (dv2_max - 700.0))

        # --- MECO derivado del ALCANCE (no constante): ecuacion de alcance de
        #     planeo en equilibrio invertida. Ruta corta -> menos V (menor apogeo).
        L_OVER_D_RANGE = 2.2   # fineza efectiva punto-a-punto (calibrable; glide real ~3.5)
        glide_range_est = max(50.0, total_dist * 0.85)
        v_meco_phys = flight_physics.burnout_velocity_for_range(glide_range_est, L_OVER_D_RANGE)
        v_inertial_max = min(v_meco_max_fuel, 7800.0, v_meco_phys)
        
        az_fwd_launch = self.geod.inv(lons[0], lats[0], lons[1], lats[1])[0]
        v_earth_local_launch = V_EQ_MPS * math.cos(math.radians(lats[0]))
        v_rel_max = math.sqrt(max(0.0, v_inertial_max**2 + v_earth_local_launch**2 - (2 * v_inertial_max * v_earth_local_launch * math.sin(math.radians((az_fwd_launch + 360) % 360)))))
        
        meco_dist = max((v_rel_max**2 - 100.0**2) / (2.0 * (1.2 * G0)) / 1000.0, total_dist * 0.15)
        beco_dist = meco_dist * 0.35 
        transition_dist = min(500.0, total_dist * 0.10)
        descent_dist = max(350.0, min(750.0, total_dist * 0.06))
        
        if total_dist < (meco_dist + transition_dist + descent_dist):
            meco_dist, transition_dist, descent_dist = total_dist * 0.40, 0.0, total_dist * 0.60
            beco_dist = meco_dist * 0.35
            
        glide_start, glide_end = meco_dist + transition_dist, total_dist - descent_dist
        glide_len = max(1.0, glide_end - glide_start)
        v_reentry_target = 6500.0 
        
        # 2. AUTOCORRECCIÓN LATERAL (Ny)
        az_fwd_full = self.geod.inv(lons[:-1], lats[:-1], lons[1:], lats[1:])[0]
        az_fwd_full = np.unwrap(np.radians(np.append(az_fwd_full, az_fwd_full[-1])))
        az_smooth = ndimage.gaussian_filter1d(az_fwd_full, sigma=4.0)
        dist_array = np.array(final_dists) * 1000.0
        dpsi_ds = np.gradient(az_smooth, dist_array)
        # Limitamos velocidad SOLO donde la curvatura es muy fuerte
        v_max_ny = np.sqrt((MAX_G_LOAD * 0.85 * G0) / (np.abs(dpsi_ds) + 1e-9))

        traj_alts, traj_vels_rel = [], []
        aoa_deg_arr = [] 
        
        # PASO A: Perfil Base — la ALTITUD emerge del planeo en equilibrio (no fija)
        WING_LOADING_PA = 2600.0   # m*g/S del orbiter (calibrable; fija el L/D~3.5)
        CL_CRUISE = 0.30           # CL de crucero hipersonico (calibrable)
        _vg, _ag = flight_physics.glide_altitude_lut(WING_LOADING_PA, CL_CRUISE)
        _vg = np.array(_vg); _ag = np.array(_ag)
        def _glide_alt(v):
            return float(np.interp(max(150.0, min(8000.0, v)), _vg, _ag))
        peak_alt = _glide_alt(v_rel_max)                 # apogeo = alt de planeo a V_MECO
        v_glide_end = max(1500.0, GLIDE_END_FRAC * v_rel_max)
        V_TERMINAL = 340.0                               # ~Mach 1.1 al cerrar el descenso (DLR no simula por debajo)
        alt_glide_end = _glide_alt(v_glide_end)

        for i, d in enumerate(final_dists):
            if d <= meco_dist:
                f = d / meco_dist if meco_dist > 0 else 1.0
                s_f = math.sin(f * math.pi / 2)
                vel_rel = 100.0 + (v_rel_max - 100.0) * (s_f**1.1)
                alt = peak_alt * s_f                      # asciende hasta el apogeo (=alt de planeo a V_MECO)
                aoa = 5.0 * f
            elif d <= glide_start:
                f = (d - meco_dist) / transition_dist if transition_dist > 0 else 1.0
                vel_rel = v_rel_max - 50.0 * f
                alt = _glide_alt(vel_rel)
                aoa = 5.0 + 30.0 * f
            elif d <= glide_end:
                f = (d - glide_start) / glide_len
                vel_rel = v_glide_end + (v_rel_max - v_glide_end) * (1.0 - f)**GLIDE_DECEL_EXP
                alt = _glide_alt(vel_rel)                 # la ALTITUD SIGUE a la velocidad (fisica, depende del alcance)
                aoa = 35.0 - 20.0 * f
            else:
                f = (d - glide_end) / descent_dist if descent_dist > 0 else 1.0
                f_clamp = max(0.0, 1.0 - f)
                vel_rel = V_TERMINAL + (v_glide_end - V_TERMINAL) * (f_clamp**1.4)
                alt = 10.0 + (alt_glide_end - 10.0) * f_clamp   # desciende hasta ~10 km
                aoa = 15.0 - 5.0 * f

            v_safe = min(vel_rel, max(150.0, float(v_max_ny[i])))
            traj_alts.append(max(0.0, float(np.real(alt))))
            traj_vels_rel.append(max(100.0, float(np.real(v_safe))))
            aoa_deg_arr.append(float(np.real(aoa)))

        # PASO B: Autocorrección Iterativa de Vuelo (Aceleración y Calor)
        for iteration in range(6):
            # 1. Forward Pass (Aceleración)
            for i in range(1, len(traj_vels_rel)):
                ds = (final_dists[i] - final_dists[i-1]) * 1000.0
                if ds > 0:
                    v_prev = traj_vels_rel[i-1]
                    v_curr = traj_vels_rel[i]
                    v_avg = max(10.0, (v_prev + v_curr) / 2.0)
                    max_dv = (MAX_G_LOAD * 0.85 * G0) * (ds / v_avg)
                    if (v_curr - v_prev) > max_dv: 
                        traj_vels_rel[i] = v_prev + max_dv
                        
            # 2. Backward Pass (Frenada)
            for i in range(len(traj_vels_rel)-2, -1, -1):
                ds = (final_dists[i+1] - final_dists[i]) * 1000.0
                if ds > 0:
                    v_next = traj_vels_rel[i+1]
                    v_curr = traj_vels_rel[i]
                    v_avg = max(10.0, (v_curr + v_next) / 2.0)
                    max_dv = (MAX_G_LOAD * 0.85 * G0) * (ds / v_avg)
                    if (v_curr - v_next) > max_dv: 
                        traj_vels_rel[i] = v_next + max_dv

            # 3. Suavizado
            traj_alts = ndimage.gaussian_filter1d(traj_alts, sigma=4.0).tolist()
            traj_vels_rel = ndimage.gaussian_filter1d(traj_vels_rel, sigma=2.0).tolist()
            
            # 4. Empuje Térmico (Solo altera altitud si viola las tolerancias, para modificar lo mínimo)
            for i in range(len(traj_alts)):
                v_rel = traj_vels_rel[i]
                if v_rel > 250.0:  
                    v_norm = max(0.01, v_rel / 10000.0)
                    rho_max_heat = (MAX_HEAT_FLUX_MW_M2 * 0.90 / (K_CHAPMAN * (v_norm**3.05)))**2
                    rho_max_q = (2.0 * (MAX_DYN_PRESSURE_KPA * 0.90) * 1000.0) / (v_rel**2)
                    rho_max_allowed = min(rho_max_heat, rho_max_q)
                    
                    if 0 < rho_max_allowed < 1.225: 
                        alt_min_segura = flight_physics.altitude_for_density(rho_max_allowed)
                        if traj_alts[i] < alt_min_segura:
                            traj_alts[i] = alt_min_segura

        # GARANTÍA ABSOLUTA DE COMBUSTIBLE
        v_fuel_cap = v_meco_max_fuel * 0.98
        traj_vels_rel = [min(v, v_fuel_cap) for v in traj_vels_rel]

        # GARANTÍA TÉRMICA DE ÚLTIMO RECURSO
        for i in range(len(traj_alts)):
            v_rel = traj_vels_rel[i]
            if v_rel > 250.0:  
                v_norm = max(0.01, v_rel / 10000.0)
                rho_max_heat = (MAX_HEAT_FLUX_MW_M2 * 0.98 / (K_CHAPMAN * (v_norm**3.05)))**2
                rho_max_q = (2.0 * (MAX_DYN_PRESSURE_KPA * 0.98) * 1000.0) / (v_rel**2)
                rho_max_allowed = min(rho_max_heat, rho_max_q)
                if 0 < rho_max_allowed < 1.225: 
                    alt_min_segura = flight_physics.altitude_for_density(rho_max_allowed)
                    if traj_alts[i] < alt_min_segura:
                        traj_alts[i] = alt_min_segura

        # Tiempos
        traj_times, cum_time = [0.0], 0.0
        for i in range(1, len(final_dists)):
            v_avg = (traj_vels_rel[i] + traj_vels_rel[i-1]) / 2.0
            if v_avg < 1.0: v_avg = 1.0
            cum_time += ((final_dists[i] - final_dists[i-1]) * 1000.0) / v_avg
            traj_times.append(cum_time)

        # FASE 6: CÁLCULO FÍSICO EXACTO
        omega_rad_s, v_cor, d_cor_arr = 7.2921e-5, 0.0, [0.0]
        gamma_arr = [0.0] * len(traj_times)
        
        for i in range(1, len(traj_times)):
            dh = (traj_alts[i] - traj_alts[i-1]) * 1000.0 
            dd = (final_dists[i] - final_dists[i-1]) * 1000.0
            gamma_arr[i] = math.atan2(dh, dd) if dd > 0 else gamma_arr[i-1]
        gamma_arr[0] = gamma_arr[1]
        
        theta_smooth = ndimage.gaussian_filter1d([math.degrees(gamma_arr[i]) + aoa_deg_arr[i] for i in range(len(traj_times))], sigma=10.0)
        
        accel_nx, accel_nz, pitch_rate_degs = [0.0]*len(traj_times), [0.0]*len(traj_times), [0.0]*len(traj_times)
        
        for i in range(1, len(traj_times)):
            dt = max(0.001, traj_times[i] - traj_times[i-1])
            lat_rad = math.radians(lats[i])
            v = traj_vels_rel[i]
            
            v_cor += (2.0 * omega_rad_s * v * math.sin(lat_rad)) * dt
            d_cor_arr.append(d_cor_arr[-1] + v_cor * dt)
            
            p_rate = (theta_smooth[i] - theta_smooth[i-1]) / dt
            # FCS: el control de vuelo limita la cabezada para respetar nz <= 2.5 g (limitador de carga)
            max_prate_rad = (MAX_G_LOAD - 1.1) * G0 / max(v, 100.0)
            p_rate_rad = max(-max_prate_rad, min(max_prate_rad, math.radians(p_rate)))
            pitch_rate_degs[i] = math.degrees(p_rate_rad)
            
            nx = ((traj_vels_rel[i] - traj_vels_rel[i-1]) / dt) / G0 * 0.5 + math.sin(gamma_arr[i])
            nz = (v * p_rate_rad) / G0 + math.cos(gamma_arr[i]) - ((v**2) / ((R_EARTH_KM + traj_alts[i]) * 1000.0) / (G0 * 0.5))
            
            accel_nx[i] = nx.real if isinstance(nx, complex) else float(nx)
            accel_nz[i] = nz.real if isinstance(nz, complex) else float(nz)
                
        accel_nx[0], accel_nz[0], pitch_rate_degs[0] = accel_nx[1], accel_nz[1], pitch_rate_degs[1]
                
        return pd.DataFrame({
            'Distance_km': final_dists, 'Lat': lats, 'Lon': lons,
            'Alt_km': traj_alts, 'Vel_mps': traj_vels_rel, 'Time_s': traj_times,
            'Coriolis_Drift_km': np.array(d_cor_arr) / 1000.0,
            'Accel_nx': accel_nx, 
            'Accel_nz': accel_nz,
            'AoA_deg': aoa_deg_arr, 
            'PitchRate_degs': np.clip(pitch_rate_degs, -0.6, 0.6).tolist(),
            'Beco_Dist_km': beco_dist, 'Meco_Dist_km': meco_dist
        })

    def evaluate_telemetry(self, traj_df: pd.DataFrame, epd: float, epd_arr: np.ndarray, carpet_arr: np.ndarray) -> dict:
        alts, vels, times = traj_df['Alt_km'].values, traj_df['Vel_mps'].values, traj_df['Time_s'].values
        accel_nx, accel_nz = traj_df['Accel_nx'].values, traj_df['Accel_nz'].values
        aoa_array, pitch_rate = traj_df['AoA_deg'].values, traj_df['PitchRate_degs'].values
        dists = traj_df['Distance_km'].values
        
        lats_traj, lons_traj = traj_df['Lat'].values, traj_df['Lon'].values
        geod = Geod(ellps='WGS84')
        az_fwd = geod.inv(lons_traj[:-1], lats_traj[:-1], lons_traj[1:], lats_traj[1:])[0]
        az_fwd = np.nan_to_num(az_fwd, nan=0.0)
        az_smooth = ndimage.gaussian_filter1d(np.unwrap(np.radians(np.append(az_fwd, az_fwd[-1]))), sigma=8.0)
        
        turn_rate_rad_s = np.zeros(len(az_smooth))
        for i in range(1, len(az_smooth)):
            dt = max(0.001, times[i] - times[i-1])
            turn_rate_rad_s[i] = (az_smooth[i] - az_smooth[i-1]) / dt
        turn_rate_rad_s[0] = turn_rate_rad_s[1]
        
        accel_ny = (vels * turn_rate_rad_s) / G0
        
        densities = np.array([flight_physics.density(float(h)) for h in alts])
        q_kpa = ((0.5 * densities * (vels**2)) / 1000.0)
        heat_flux_mw_m2 = K_CHAPMAN * np.sqrt(densities) * ((vels/10000.0)**3.05)
        
        meco_idx = int(np.argmax(vels))
        v_meco = vels[meco_idx]
        
        max_mass_ratio_2 = (self.orbiter_prop_t * 0.98 / self.orbiter_dry_t) + 1.0
        max_dv_stage2 = math.log(max_mass_ratio_2) * G0 * self.isp_vac
        v_beco = max(100.0, v_meco + 700.0 - max_dv_stage2)
        
        beco_idx = int(np.argmin(np.abs(vels[:meco_idx+1] - v_beco)))
        
        mass_ratio_1 = math.exp((v_beco + 800.0) / (G0 * self.isp_vac))
        consumed_booster = (self.booster_dry_t + self.orbiter_dry_t + self.orbiter_prop_t) * (mass_ratio_1 - 1)
        mass_ratio_2 = math.exp(max(0.0, (v_meco - v_beco) + 700.0) / (G0 * self.isp_vac))
        consumed_orbiter = self.orbiter_dry_t * (mass_ratio_2 - 1)
        
        total_consumed = consumed_booster + consumed_orbiter
        h2o_emission = (total_consumed * (self.o_f_ratio / (self.o_f_ratio + 1.0))) * (36.0 / 32.0)
        
        max_q, max_h = float(np.max(q_kpa)), float(np.max(heat_flux_mw_m2))
        max_nx = float(np.max(np.abs(accel_nx)))
        max_nz = float(np.max(np.abs(accel_nz)))
        max_ny = float(np.max(np.abs(accel_ny)))

        # Verificación con un 5% de tolerancia numérica en las crestas temporales
        is_prop_valid = (consumed_booster <= self.booster_prop_t * 1.05) and (consumed_orbiter <= self.orbiter_prop_t * 1.05)
        is_q_valid = max_q <= MAX_DYN_PRESSURE_KPA * 1.5
        is_h_valid = max_h <= MAX_HEAT_FLUX_MW_M2 * 1.5
        is_ny_valid = max_ny <= MAX_G_LOAD * 1.5
        is_nx_valid = max_nx <= MAX_G_LOAD * 1.5
        is_nz_valid = max_nz <= MAX_G_LOAD * 1.5

        is_route_completely_safe = (is_q_valid and is_h_valid and is_prop_valid and is_ny_valid and is_nx_valid and is_nz_valid)
        
        # Guardamos el "Constraint Error" para encontrar la ruta MÁS cercana a ser validada en caso de fallo general.
        error_q = max(0.0, max_q - MAX_DYN_PRESSURE_KPA * 1.05) / MAX_DYN_PRESSURE_KPA
        error_h = max(0.0, max_h - MAX_HEAT_FLUX_MW_M2 * 1.05) / MAX_HEAT_FLUX_MW_M2
        error_prop = max(0.0, total_consumed - self.max_prop_t * 1.05) / self.max_prop_t
        error_ny = max(0.0, max_ny - MAX_G_LOAD * 1.25) / MAX_G_LOAD
        error_nx = max(0.0, max_nx - MAX_G_LOAD * 1.25) / MAX_G_LOAD
        error_nz = max(0.0, max_nz - MAX_G_LOAD * 1.25) / MAX_G_LOAD
        
        total_error = error_q + error_h + error_prop + error_ny + error_nx + error_nz

        fail_reasons = []
        if not is_q_valid: fail_reasons.append(f"Max Q ({max_q:.1f})")
        if not is_h_valid: fail_reasons.append(f"Calor ({max_h:.1f})")
        if not is_prop_valid: fail_reasons.append(f"Propelente ({total_consumed:.0f}t)")
        if not is_ny_valid: fail_reasons.append(f"Ny ({max_ny:.1f}G)")
        if not is_nx_valid: fail_reasons.append(f"Nx ({max_nx:.1f}G)")
        if not is_nz_valid: fail_reasons.append(f"Nz ({max_nz:.1f}G)")
        
        return {
            'Mission_Class': self.mission_class, 'PAX': self.pax,
            'Max_Prop_tons': self.max_prop_t, 'Propellant_tons': total_consumed,
            'H2O_Emission_tons': h2o_emission, 'H2_Emission_tons': total_consumed - h2o_emission,
            'Dry_Mass_tons': self.dry_mass_t, 'GLOW_tons': self.dry_mass_t + self.max_prop_t,
            'Max_Q_kPa': max_q, 'Max_HeatFlux_MWm2': max_h,
            'Travel_Time_min': times[-1] / 60.0, 'Population_Disturbance': epd,
            'Total_Distance_km': dists[-1],
            'IsValid': is_route_completely_safe,
            'Constraint_Error': total_error,
            'Fail_Reasons': fail_reasons,
            'Q_Array': q_kpa, 'Heat_Array': heat_flux_mw_m2, 'Mach_Array': vels / SPEED_OF_SOUND_MPS,
            'EPD_Array': epd_arr, 'Carpet_Array': carpet_arr,
            'Nx_Array': accel_nx, 'Nz_Array': accel_nz, 'Ny_Array': accel_ny,
            'Max_Nx': max_nx, 'Max_Nz': max_nz, 'Max_Ny': max_ny,
            'AoA_Array': aoa_array, 'PitchRate_Array': pitch_rate,
            'Max_AoA': np.max(aoa_array), 'Max_PitchRate': np.max(np.abs(pitch_rate)),
            'Stage2_Burn_s': max(0.0, float(times[meco_idx] - times[beco_idx])),
            'Beco_Idx': beco_idx, 'Meco_Idx': meco_idx
        }


# ==========================================
# 4. OPTIMIZADOR Y VISUALIZADOR
# ==========================================
class MultiObjectiveOptimizer:
    def __init__(self, w_pop=0.75, w_heat=0.05, w_energy=0.05, w_time=0.15,
                 w_abort=0.0, abort_penalty_scale=0.0):
        w_pop, w_heat, w_energy, w_time = max(0.0, float(w_pop)), max(0.0, float(w_heat)), max(0.0, float(w_energy)), max(0.0, float(w_time))
        tot = w_pop + w_heat + w_energy + w_time
        if tot <= 0.0001: w_pop = w_heat = w_energy = w_time = 0.25
        else: w_pop /= tot; w_heat /= tot; w_energy /= tot; w_time /= tot
        self.weights = [w_pop, w_heat, w_energy, w_time]
        # --- Punto 1: aborto como objetivo blando (off por defecto => ranking idéntico) ---
        # w_abort: peso del objetivo "minimizar zona sin cobertura de aborto".
        # abort_penalty_scale: penalización extra (en unidades de coste) a rutas
        # cuyo aborto NO es seguro, proporcional a su error de seguridad. Pon, p.ej.,
        # w_abort=0.15 y abort_penalty_scale=50 para que el aborto influya/restrinja.
        self.w_abort = max(0.0, float(w_abort))
        self.abort_penalty_scale = max(0.0, float(abort_penalty_scale))

    def _normalize_rank(self, values: np.ndarray) -> np.ndarray:
        if len(values) <= 1:
            return np.zeros_like(values, dtype=float)
        ranks = pd.Series(values).rank(method='min').values - 1.0
        max_rank = np.max(ranks)
        if max_rank > 0:
            return ranks / max_rank
        return np.zeros_like(values, dtype=float)

    def rank_routes(self, eval_batch: dict) -> list:
        names = list(eval_batch.keys())
        
        pops = np.array([v['Population_Disturbance'] for v in eval_batch.values()])
        heats = np.array([v['Max_HeatFlux_MWm2'] for v in eval_batch.values()])
        energies = np.array([v['Propellant_tons'] for v in eval_batch.values()])
        times = np.array([v['Travel_Time_min'] for v in eval_batch.values()])
        
        is_valid = np.array([v['IsValid'] for v in eval_batch.values()])
        errors = np.array([v.get('Constraint_Error', 0.0) for v in eval_batch.values()])
        
        norm_pops = self._normalize_rank(pops)
        norm_heats = self._normalize_rank(heats)
        norm_energies = self._normalize_rank(energies)
        norm_times = self._normalize_rank(times)
        
        matrix = np.column_stack((norm_pops, norm_heats, norm_energies, norm_times))
        costs = np.dot(matrix, self.weights)

        # --- Punto 1: aborto como objetivo blando + penalización (off por defecto) ---
        if self.w_abort > 0.0 or self.abort_penalty_scale > 0.0:
            cov = np.array([v.get('Abort_Coverage_Total', 1.0) for v in eval_batch.values()])
            apen = np.array([v.get('Abort_Penalty', 0.0) for v in eval_batch.values()])
            if self.w_abort > 0.0:
                # objetivo: minimizar la fracción SIN cobertura de aborto
                costs = costs + self.w_abort * self._normalize_rank(1.0 - cov)
            if self.abort_penalty_scale > 0.0:
                costs = costs + self.abort_penalty_scale * apen

        # Rutas inválidas reciben una penalización severa, pero priorizando las que están
        # "más cerca" de ser válidas gracias al valor (errors * 100)
        costs[~is_valid] += 1000.0 + (errors[~is_valid] * 100.0)
        
        return sorted(zip(names, costs), key=lambda x: x[1])

class MissionVisualizer:
    def __init__(self, temp_dir):
        self.temp_dir = temp_dir
        self.colors = ['#ef4444', '#3b82f6', '#10b981', '#f59e0b', '#8b5cf6']
        self.geod = Geod(ellps='WGS84')

    @staticmethod
    def split_antimeridian(lats, lons):
        """
        Inserta None en lat/lon donde la trayectoria cruza el antimeridiano (±180°).
        Esto evita que Plotly dibuje una línea horizontal al revés en mapas 2D planos.
        Sin este corte, una ruta que va de Europa a Australia pasando por el Pacífico
        aparece dibujada de este a oeste en lugar de oeste a este.
        """
        lats_out, lons_out = [lats[0]], [lons[0]]
        for i in range(1, len(lats)):
            if lats[i] is None or lons[i] is None:
                lats_out.append(None); lons_out.append(None)
                continue
            dlon = lons[i] - lons[i-1]
            if abs(dlon) > 180.0:
                # Cruce del antimeridiano: insertar None para cortar el trazo
                lats_out.append(None); lons_out.append(None)
            lats_out.append(lats[i]); lons_out.append(lons[i])
        return lats_out, lons_out

    def create_3d_map(self, top_5, eval_trajectories, telemetry_batch, sp_ori, sp_des, ground_track_ori=None, ground_track_des=None):
        fig = go.Figure()
        
        az_ori_min = float(sp_ori.get('Min_Azimuth', 0.0))
        az_ori_max = float(sp_ori.get('Max_Azimuth', 360.0))
        cone_lons, cone_lats = [sp_ori['Lon']], [sp_ori['Lat']]
        angles = np.linspace(az_ori_min, az_ori_max, 30) if az_ori_min <= az_ori_max else list(np.linspace(az_ori_min, 360, 15)) + list(np.linspace(0, az_ori_max, 15))
        for a in angles:
            lo, la, _ = self.geod.fwd(sp_ori['Lon'], sp_ori['Lat'], a, 1500000)
            cone_lons.append(lo); cone_lats.append(la)
        cone_lons.append(sp_ori['Lon']); cone_lats.append(sp_ori['Lat'])
        fig.add_trace(go.Scattergeo(lon=cone_lons, lat=cone_lats, mode='lines', fill='toself', fillcolor='rgba(239, 68, 68, 0.2)', line=dict(color='rgba(239, 68, 68, 0.8)', width=1), name=f"Launch Corridor"))

        az_des_min = float(sp_des.get('Min_Azimuth', 0.0))
        az_des_max = float(sp_des.get('Max_Azimuth', 360.0))
        cone_lons, cone_lats = [sp_des['Lon']], [sp_des['Lat']]
        angles = np.linspace(az_des_min, az_des_max, 30) if az_des_min <= az_des_max else list(np.linspace(az_des_min, 360, 15)) + list(np.linspace(0, az_des_max, 15))
        for a in angles:
            lo, la, _ = self.geod.fwd(sp_des['Lon'], sp_des['Lat'], a, 1500000)
            cone_lons.append(lo); cone_lats.append(la)
        cone_lons.append(sp_des['Lon']); cone_lats.append(sp_des['Lat'])
        fig.add_trace(go.Scattergeo(lon=cone_lons, lat=cone_lats, mode='lines', fill='toself', fillcolor='rgba(59, 130, 246, 0.2)', line=dict(color='rgba(59, 130, 246, 0.8)', width=1), name=f"Landing Approach"))

        if ground_track_ori:
            fig.add_trace(go.Scattergeo(lat=[ground_track_ori[0][0], ground_track_ori[1][0]], lon=[ground_track_ori[0][1], ground_track_ori[1][1]], mode='lines', line=dict(width=2.5, color='#cbd5e1', dash='dot')))
        if ground_track_des:
            fig.add_trace(go.Scattergeo(lat=[ground_track_des[0][0], ground_track_des[1][0]], lon=[ground_track_des[0][1], ground_track_des[1][1]], mode='lines', line=dict(width=2.5, color='#cbd5e1', dash='dot')))

        for i, (name, _) in enumerate(top_5):
            traj, tel = eval_trajectories[name], telemetry_batch[name]
            c = self.colors[i % len(self.colors)]
            tr_lats, tr_lons = self.split_antimeridian(traj['Lat'].tolist(), traj['Lon'].tolist())
            fig.add_trace(go.Scattergeo(lat=tr_lats, lon=tr_lons, mode='lines', line=dict(width=4 if i==0 else 2, color=c), opacity=1.0 if i==0 else 0.4, name=f"Rank {i+1}"))
            if i == 0:
                fig.add_trace(go.Scattergeo(lat=[traj['Lat'].iloc[tel['Beco_Idx']]], lon=[traj['Lon'].iloc[tel['Beco_Idx']]], mode='markers+text', marker=dict(size=9, color='orange', symbol='triangle-up'), text=["BECO"], textposition="bottom right", showlegend=False))
                fig.add_trace(go.Scattergeo(lat=[traj['Lat'].iloc[tel['Meco_Idx']]], lon=[traj['Lon'].iloc[tel['Meco_Idx']]], mode='markers+text', marker=dict(size=10, color='yellow', symbol='x'), text=["MECO"], textposition="top right", showlegend=False))

        best_traj = eval_trajectories[top_5[0][0]]
        fig.update_layout(height=400, margin={"r":0,"t":0,"l":0,"b":0}, geo=dict(projection_type='orthographic', showland=True, landcolor='#1f2937', showocean=True, oceancolor='#0b0f19', showcountries=True, countrycolor='#374151', center=dict(lat=best_traj['Lat'].iloc[len(best_traj)//2], lon=best_traj['Lon'].iloc[len(best_traj)//2]), projection_rotation=dict(lon=best_traj['Lon'].iloc[len(best_traj)//2], lat=best_traj['Lat'].iloc[len(best_traj)//2], roll=0)), paper_bgcolor='#0b0f19', plot_bgcolor='#0b0f19', showlegend=False)
        plot_path = os.path.join(self.temp_dir, "plot_ui.html")
        fig.write_html(plot_path, include_plotlyjs='cdn')
        return plot_path

    def create_dashboard(self, top_5, eval_trajectories, telemetry_batch):
        fig = make_subplots(rows=5, cols=2, subplot_titles=("Altitude vs Distance (km)", "Rel. Velocity vs Dist (km/s)", "Mach Number vs Time (min)", "Peak Heat Flux vs Dist (MW/m²)", "Dyn Pressure vs Dist (kPa)", "Local EPD vs Distance", "Axial G-Load (n_x) vs Dist", "G-Loads (n_z, n_y) vs Dist", "Angle of Attack (AoA) vs Dist", "Pitching Rate (deg/s) vs Dist"), vertical_spacing=0.06)
        max_dist = 0
        for i, (name, _) in enumerate(top_5):
            traj, tel, c = eval_trajectories[name], telemetry_batch[name], self.colors[i % len(self.colors)]
            lbl = f"Rank {i+1}"
            max_dist = max(max_dist, traj['Distance_km'].values[-1])
            fig.add_trace(go.Scatter(x=traj['Distance_km'], y=traj['Alt_km'], mode='lines', line=dict(color=c), name=lbl, legendgroup=lbl), row=1, col=1)
            if i == 0:
                fig.add_trace(go.Scatter(x=[traj['Distance_km'].iloc[tel['Beco_Idx']]], y=[traj['Alt_km'].iloc[tel['Beco_Idx']]], mode='markers+text', marker=dict(color='orange', size=9, symbol='triangle-up'), text=["BECO"], textposition="bottom center", showlegend=False), row=1, col=1)
                fig.add_trace(go.Scatter(x=[traj['Distance_km'].iloc[tel['Meco_Idx']]], y=[traj['Alt_km'].iloc[tel['Meco_Idx']]], mode='markers+text', marker=dict(color='yellow', size=10, symbol='x'), text=["MECO"], textposition="top center", showlegend=False), row=1, col=1)
            fig.add_trace(go.Scatter(x=traj['Distance_km'], y=traj['Vel_mps']/1000.0, mode='lines', line=dict(color=c), showlegend=False, legendgroup=lbl), row=1, col=2)
            fig.add_trace(go.Scatter(x=traj['Time_s']/60.0, y=tel['Mach_Array'], mode='lines', line=dict(color=c), showlegend=False, legendgroup=lbl), row=2, col=1)
            fig.add_trace(go.Scatter(x=traj['Distance_km'], y=tel['Heat_Array'], mode='lines', line=dict(color=c), showlegend=False, legendgroup=lbl), row=2, col=2)
            fig.add_trace(go.Scatter(x=traj['Distance_km'], y=tel['Q_Array'], mode='lines', line=dict(color=c), showlegend=False, legendgroup=lbl), row=3, col=1)
            fig.add_trace(go.Scatter(x=traj['Distance_km'], y=tel['EPD_Array'], mode='lines', line=dict(color=c), fill='tozeroy', showlegend=False, legendgroup=lbl), row=3, col=2)
            fig.add_trace(go.Scatter(x=traj['Distance_km'], y=tel['Nx_Array'], mode='lines', line=dict(color=c), showlegend=False, legendgroup=lbl), row=4, col=1)
            fig.add_trace(go.Scatter(x=traj['Distance_km'], y=tel['Nz_Array'], mode='lines', line=dict(color=c), showlegend=False, legendgroup=lbl, name="n_z"), row=4, col=2)
            fig.add_trace(go.Scatter(x=traj['Distance_km'], y=tel['Ny_Array'], mode='lines', line=dict(width=1.5, color=c, dash='dot'), showlegend=False, legendgroup=lbl, name="n_y (Lat)"), row=4, col=2)
            fig.add_trace(go.Scatter(x=traj['Distance_km'], y=tel['AoA_Array'], mode='lines', line=dict(color=c), showlegend=False, legendgroup=lbl), row=5, col=1)
            fig.add_trace(go.Scatter(x=traj['Distance_km'], y=tel['PitchRate_Array'], mode='lines', line=dict(color=c), showlegend=False, legendgroup=lbl), row=5, col=2)
        
        fig.add_trace(go.Scatter(x=[0, max_dist], y=[MAX_HEAT_FLUX_MW_M2, MAX_HEAT_FLUX_MW_M2], mode='lines', line=dict(color="gray", dash="dash"), showlegend=False), row=2, col=2)
        fig.add_trace(go.Scatter(x=[0, max_dist], y=[MAX_DYN_PRESSURE_KPA, MAX_DYN_PRESSURE_KPA], mode='lines', line=dict(color="gray", dash="dash"), showlegend=False), row=3, col=1)
        fig.add_trace(go.Scatter(x=[0, max_dist], y=[MAX_G_LOAD, MAX_G_LOAD], mode='lines', line=dict(color="gray", dash="dash"), showlegend=False), row=4, col=1)
        fig.add_trace(go.Scatter(x=[0, max_dist], y=[MAX_G_LOAD, MAX_G_LOAD], mode='lines', line=dict(color="gray", dash="dash"), showlegend=False), row=4, col=2)
        
        fig.update_layout(height=1000, margin={"r":10,"t":40,"l":10,"b":10}, paper_bgcolor='#0b0f19', plot_bgcolor='#111827', font=dict(color='#9ca3af'), legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        dash_path = os.path.join(self.temp_dir, "dash_ui.html")
        fig.write_html(dash_path, include_plotlyjs='cdn')
        return dash_path


# ==========================================
# 5. ORQUESTADOR PRINCIPAL
# ==========================================
def run_full_analysis(sp_ori_dict, sp_des_dict, lat_o, lon_o, lat_d, lon_d, is_door, temp_dir, w_pop=0.75, w_heat=0.05, w_fuel=0.05, w_time=0.15, w_abort=0.0, abort_penalty_scale=0.0):
    geod = Geod(ellps='WGS84')
    direct_dist = geod.inv(sp_ori_dict['Lon'], sp_ori_dict['Lat'], sp_des_dict['Lon'], sp_des_dict['Lat'])[2] / 1000.0

    eff_dist = direct_dist * 1.12
    if eff_dist < 7000.0: raise ValueError(f"Ruta demasiado corta ({direct_dist:.0f} km ortodrómicos). El concepto SpaceLiner no es viable.")
    mission_class = 3 if eff_dist <= 9100.0 else (2 if eff_dist <= 12500.0 else 1)

    def calcular_margen_circular(min_az, max_az, porcentaje=0.20):
        if max_az >= min_az:
            ancho_total = max_az - min_az
        else:
            ancho_total = (360 - min_az) + max_az
        margen = ancho_total * porcentaje
        nuevo_min = (min_az + margen) % 360
        nuevo_max = (max_az - margen) % 360
        return nuevo_min, nuevo_max

    raw_ori_min = float(sp_ori_dict.get('Min_Azimuth', 0.0))
    raw_ori_max = float(sp_ori_dict.get('Max_Azimuth', 360.0))
    az_ori_min, az_ori_max = calcular_margen_circular(raw_ori_min, raw_ori_max)

    raw_des_min = float(sp_des_dict.get('Min_Azimuth', 0.0))
    raw_des_max = float(sp_des_dict.get('Max_Azimuth', 360.0))
    az_des_min, az_des_max = calcular_margen_circular(raw_des_min, raw_des_max)

    pop_model = PopulationIntegrator()

    N_AZ = 15
    tensions_to_test = np.linspace(0.05, 1.1, 9)   # incluye tensiones muy bajas para rutas casi-geodésicas
    # MODIFICACIÓN 1: Ampliamos los imanes radiales para incluir distancias de sobrepaso
    imán_fracs = [0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 1.05, 1.15, 1.30]

    def fwd_point(lat_deg, lon_deg, az_deg, dist_km):
        lat = math.radians(lat_deg)
        lon = math.radians(lon_deg)
        az  = math.radians(az_deg)
        d   = dist_km / R_EARTH_KM  
        sin_lat2 = (math.sin(lat) * math.cos(d) +
                    math.cos(lat) * math.sin(d) * math.cos(az))
        sin_lat2 = max(-1.0, min(1.0, sin_lat2))
        lat2 = math.asin(sin_lat2)
        lon2 = lon + math.atan2(
            math.sin(az) * math.sin(d) * math.cos(lat),
            math.cos(d) - math.sin(lat) * math.sin(lat2)
        )
        lon2_deg = (math.degrees(lon2) + 180.0) % 360.0 - 180.0
        return math.degrees(lat2), lon2_deg

    scan_az_min = raw_ori_min
    scan_az_max = raw_ori_max

    if scan_az_min <= scan_az_max:
        az_samples = np.linspace(scan_az_min, scan_az_max, N_AZ)
    else:
        span_a = 360.0 - scan_az_min
        span_b = scan_az_max
        total  = span_a + span_b
        n_a = max(1, round(N_AZ * span_a / total))
        n_b = max(1, N_AZ - n_a)
        az_samples = np.concatenate([
            np.linspace(scan_az_min, 360.0, n_a, endpoint=False),
            np.linspace(0.0, scan_az_max, n_b)
        ])

    gc_az = geod.inv(sp_ori_dict['Lon'], sp_ori_dict['Lat'], sp_des_dict['Lon'], sp_des_dict['Lat'])[0] % 360.0
    route_ew_component = abs(math.sin(math.radians(gc_az)))
    if route_ew_component < 0.4:
        perp_east = (gc_az + 90.0) % 360.0
        perp_west = (gc_az - 90.0) % 360.0
        extra_az = [
            CartesianGeometry.clamp_azimuth(perp_east, scan_az_min, scan_az_max),
            CartesianGeometry.clamp_azimuth(perp_west, scan_az_min, scan_az_max),
        ]
        az_samples = np.unique(np.concatenate([az_samples, extra_az]))

    magnet_points = []
    
    # ── IMANES RADIALES DESDE EL ORIGEN ──
    # is_structural=False: solo se evalúan con la Bézier 4º orden tradicional
    # (un imán "atrayente" centrado en t=0.5). Estos imanes ya generan rutas
    # con curvatura natural; no necesitan t_split variable.
    for az in az_samples:
        for frac in imán_fracs:
            dist_km = direct_dist * frac
            m_lat, m_lon = fwd_point(sp_ori_dict['Lat'], sp_ori_dict['Lon'], az, dist_km)
            magnet_points.append((m_lat, m_lon, az, False))

    # ── IMANES ADICIONALES: interpolados sobre el Gran Círculo ortodrómico ──
    # is_structural=True: se evalúan con la doble Bézier C1 y t_splits variables
    # ([0.30, 0.50, 0.70, 0.85]), generando familias de rutas donde el "punto
    # de cambio de dirección" cae al 30%, 50%, 70% o 85% del trayecto. Esto
    # produce variedad geométrica que con un único t=0.5 era imposible obtener.
    gc_fracs_direct = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
    az_gc_clamped = CartesianGeometry.clamp_azimuth(gc_az, scan_az_min, scan_az_max)
    for frac in gc_fracs_direct:
        dist_m = direct_dist * frac * 1000.0  # geod.fwd espera metros
        m_lon, m_lat, _ = geod.fwd(
            sp_ori_dict['Lon'], sp_ori_dict['Lat'],
            gc_az,
            dist_m
        )
        magnet_points.append((m_lat, m_lon, az_gc_clamped, True))
        
    # ── MODIFICACIÓN 2: IMANES DE SOBREPASO INVERSOS (Desde destino) ──
    # Generamos imanes proyectados "hacia atrás" desde el destino, mapeando
    # el corredor de aterrizaje para asegurar generar geometrías de "gancho".
    # N_AZ_DES = 16 (antes 10): mayor densidad azimutal alrededor del destino
    # → más cobertura geométrica en zonas como "este del destino", críticas
    # para rutas que cruzan el meridiano del destino y aterrizan desde el
    # lado opuesto al origen.
    N_AZ_DES = 16
    if az_des_min <= az_des_max:
        az_des_samples = np.linspace(az_des_min, az_des_max, N_AZ_DES)
    else:
        span_a = 360.0 - az_des_min
        span_b = az_des_max
        total  = span_a + span_b
        n_a = max(1, round(N_AZ_DES * span_a / total))
        n_b = max(1, N_AZ_DES - n_a)
        az_des_samples = np.concatenate([
            np.linspace(az_des_min, 360.0, n_a, endpoint=False),
            np.linspace(0.0, az_des_max, n_b)
        ])

    # Fracciones de la distancia origen-destino donde se colocan los imanes
    # del bloque "sobrepaso inverso". Las fracciones grandes (0.50, 0.65) son
    # CRÍTICAS para rutas largas: colocan los imanes suficientemente lejos del
    # destino como para que la curva Bézier los alcance con suavidad. Sin
    # estas fracciones, los imanes en zonas como "Pacífico oriental al este
    # del meridiano del destino" caen demasiado cerca del aterrizaje, forzando
    # geometrías en U muy cerradas que el filtro MAX_HEADING_DEG=30° rechaza.
    #
    # Verificado empíricamente para Nordholz→Rockhampton:
    #   - frac=0.25, bearing 45°: 0/36 rutas pasan los filtros
    #   - frac=0.50, bearing 45°: 14/36 rutas pasan ✓
    #   - frac=0.65, bearing 68°: 34/36 rutas pasan ✓✓
    overshoot_fracs = [0.05, 0.15, 0.25, 0.35, 0.50, 0.65]
    for az_llegada in az_des_samples:
        # El imán se coloca de donde "viene" la nave (180 grados opuesto a su llegada)
        az_hacia_iman = (az_llegada + 180.0) % 360.0
        for frac in overshoot_fracs:
            dist_km = direct_dist * frac
            m_lat, m_lon = fwd_point(sp_des_dict['Lat'], sp_des_dict['Lon'], az_hacia_iman, dist_km)
            
            # Para la Bézier, calculamos el azimut directo desde el origen hasta este 
            # nuevo imán lejano y lo clampamos al corredor de salida.
            az_desde_origen = geod.inv(sp_ori_dict['Lon'], sp_ori_dict['Lat'], m_lon, m_lat)[0]
            az_salida = CartesianGeometry.clamp_azimuth(az_desde_origen, scan_az_min, scan_az_max)
            
            magnet_points.append((m_lat, m_lon, az_salida, True))
    # ────────────────────────────────────────────────────────────────────────

    _sw_total = w_pop + w_heat + w_fuel + w_time
    if _sw_total <= 0.0:
        _sw_pop, _sw_heat, _sw_fuel, _sw_time = 0.25, 0.25, 0.25, 0.25
    else:
        _sw_pop  = w_pop  / _sw_total
        _sw_heat = w_heat / _sw_total
        _sw_fuel = w_fuel / _sw_total
        _sw_time = w_time / _sw_total
        
    _sw_efficiency = _sw_time + _sw_heat + _sw_fuel  
    _SW_TIEBREAK = 1e-3

    candidates = []

    # ── ESTRATEGIA DE PARAMETRIZACIÓN ─────────────────────────────────────
    # Para imanes ESTRUCTURALES (GC, sobrepaso inverso) probamos la doble
    # Bézier C1 con cuatro t_splits que cubren todo el rango: 0.30 (giro
    # temprano, curvatura concentrada al inicio), 0.50 (clásico, equivalente
    # a la Bézier 4º orden), 0.70 (giro tardío) y 0.85 (giro muy tardío,
    # crítico cuando el imán está "más allá" del trayecto natural — por
    # ejemplo, en el lado opuesto del GC respecto al origen).
    #
    # Para imanes LATERALES (radiales desde el origen) mantenemos la Bézier
    # 4º orden original con t_split implícito en 0.5, ya que estos imanes
    # generan suficiente variedad lateral por sí mismos sin necesidad de
    # explorar diferentes t_splits.
    T_SPLITS_STRUCTURAL = [0.30, 0.50, 0.70, 0.85]
    T_SPLITS_LATERAL    = [0.50]  # solo el clásico

    for (mid_lat, mid_lon, az_salida, is_structural) in magnet_points:
        t_splits_this_magnet = T_SPLITS_STRUCTURAL if is_structural else T_SPLITS_LATERAL

        for t_split in t_splits_this_magnet:
            for t_factor in tensions_to_test:

                az_ori_clamped = az_salida

                backward_az = geod.inv(sp_des_dict['Lon'], sp_des_dict['Lat'], mid_lon, mid_lat)[0]
                clamped_backward_az = CartesianGeometry.clamp_azimuth(backward_az, az_des_min, az_des_max)
                az_des_clamped = (clamped_backward_az + 180.0) % 360.0

                # Selección del generador según si es estructural o lateral
                if is_structural:
                    # Doble Bézier C1: el imán se sitúa exactamente en t=t_split del recorrido
                    test_lats, test_lons = CartesianGeometry.generate_3d_double_bezier(
                        sp_ori_dict['Lat'], sp_ori_dict['Lon'], az_ori_clamped,
                        sp_des_dict['Lat'], sp_des_dict['Lon'], az_des_clamped,
                        mid_lat, mid_lon,
                        t_split=t_split,
                        tension_factor=t_factor,
                        num_points=35
                    )
                else:
                    # Bézier 4º orden clásica (comportamiento idéntico al previo)
                    test_lats, test_lons = CartesianGeometry.generate_3d_bezier(
                        sp_ori_dict['Lat'], sp_ori_dict['Lon'], az_ori_clamped,
                        sp_des_dict['Lat'], sp_des_dict['Lon'], az_des_clamped,
                        mid_lat, mid_lon, t_factor, num_points=35
                    )

                if max(test_lats) >= 88.5 or min(test_lats) <= -88.5:
                    continue

                # ── FILTRO DE SUAVIDAD ──────────────────────────────────────────
                # Calcula el heading (azimut) entre puntos consecutivos y descarta
                # rutas con cambios bruscos de dirección.
                # Causas habituales: imán muy cercano al spaceport (frac extremo),
                # tensión alta con imán lateral, o combinación geométrica inconsistente.
                #
                # Criterios de descarte:
                #  1. Ningún cambio de heading entre segmentos > MAX_HEADING_DEG
                #  2. El heading total acumulado (giro neto de la ruta) no supera
                #     TOTAL_HEADING_DEG — evita rutas en espiral o con U completa.
                MAX_HEADING_DEG   = 30.0   # máximo giro por segmento (subido de 25° para no descartar rutas directas)
                TOTAL_HEADING_DEG = 500.0  # máximo giro total acumulado
                headings_fwd = geod.inv(test_lons[:-1], test_lats[:-1],
                                        test_lons[1:],  test_lats[1:])[0]
                heading_changes = []
                is_smooth = True
                for k in range(1, len(headings_fwd)):
                    dh = ((headings_fwd[k] - headings_fwd[k-1] + 180.0) % 360.0) - 180.0
                    heading_changes.append(abs(dh))
                    if abs(dh) > MAX_HEADING_DEG:
                        is_smooth = False
                        break
                if not is_smooth:
                    continue
                if sum(heading_changes) > TOTAL_HEADING_DEG:
                    continue
                # ────────────────────────────────────────────────────────────────

                _, _, d_arr = geod.inv(test_lons[:-1], test_lats[:-1], test_lons[1:], test_lats[1:])
                total_d = sum(d_arr) / 1000.0

                if total_d > (direct_dist * 3.5): continue

                n_pts = len(test_lats)
                land_penalty = 0.0
                raw_pop_cost = 0.0

                for lat, lon in zip(test_lats, test_lons):
                    dens, is_land = pop_model.get_density_and_land(lat, lon)
                    if is_land:
                        land_penalty += 1.0
                        raw_pop_cost += 1.0 + math.log1p(dens)

                norm_dist = total_d / direct_dist
                norm_pop_score = min(1.0, (raw_pop_cost / n_pts) / 10.0)
                norm_eff_score = min(1.0, max(0.0, (norm_dist - 1.0) / 1.5))

                score = (_sw_pop * norm_pop_score) + ((_sw_efficiency + _SW_TIEBREAK) * norm_eff_score)
                pop_penalty = raw_pop_cost

                candidates.append({
                    'lat': mid_lat, 'lon': mid_lon, 'tension': t_factor,
                    't_split': t_split,
                    'is_structural': is_structural,
                    'score': score, 'az_salida': az_salida,
                    'norm_dist': norm_dist, 'pop_penalty': pop_penalty,
                    'land_penalty': land_penalty,
                    'debug_lats': list(test_lats), 'debug_lons': list(test_lons),
                })

    if not candidates:
        raise ValueError("El escáner no generó ningún candidato válido. Revisa los azimuts del espaciopuerto.")

    # ───────────────────────────────────────────────────────────────────────
    # SELECCIONAMOS LAS 150 MEJORES PARA APLICAR EL CORRECTOR ADAPTATIVO
    # ───────────────────────────────────────────────────────────────────────
    best_candidates = sorted(candidates, key=lambda x: x['score'])[:150]

    physics_eval = PhysicsEngine(mission_class=mission_class)
    telemetry_batch, eval_trajectories = {}, {}

    # --- Punto 1: analizador de aborto (sitios = TODOS los puertos con pista) ---
    # Se cargan todos los spaceports con aterrizaje horizontal (sin filtrar por
    # escenario: en emergencia se diverge a cualquier pista existente). El ráster
    # de población se reutiliza como función land/sea para el amaraje en océano.
    abort_analyzer = None
    if HAS_ABORT:
        try:
            _abort_sites = load_abort_landing_sites(scenario=None)
            _land_sea = None
            if getattr(pop_model, "raster_available", False):
                _land_sea = lambda la, lo: pop_model.get_density_and_land(la, lo)[1]
            abort_analyzer = AbortCoverageAnalyzer(
                _abort_sites, CapsuleParams(),
                allow_ocean_ditch=True, land_sea_fn=_land_sea,
            )
        except Exception:
            abort_analyzer = None
    
    for cand in best_candidates:
        mid_lat, mid_lon, t_factor = cand['lat'], cand['lon'], cand['tension']
        t_split_cand = cand.get('t_split', 0.5)
        is_struct_cand = cand.get('is_structural', False)
        name = f"Route_[{mid_lat:.0f},{mid_lon:.0f}]_T{t_factor:.2f}_S{t_split_cand:.2f}"
        
        raw_min = float(sp_ori_dict.get('Min_Azimuth', 0.0))
        raw_max = float(sp_ori_dict.get('Max_Azimuth', 360.0))

        if raw_max >= raw_min:
            arc_width = raw_max - raw_min
        else:
            arc_width = (360 - raw_min) + raw_max

        margin = arc_width * 0.20

        clamping_min = (raw_min + margin) % 360
        clamping_max = (raw_max - margin) % 360

        az_ori_clamped = CartesianGeometry.clamp_azimuth(
            geod.inv(sp_ori_dict['Lon'], sp_ori_dict['Lat'], mid_lon, mid_lat)[0], 
            clamping_min, 
            clamping_max
        )
        
        backward_az = geod.inv(sp_des_dict['Lon'], sp_des_dict['Lat'], mid_lon, mid_lat)[0]
        clamped_backward_az = CartesianGeometry.clamp_azimuth(backward_az, az_des_min, az_des_max)
        az_des_clamped = (clamped_backward_az + 180.0) % 360.0

        # Reproducir la curva con la MISMA función que la generó en el escáner
        # (la doble Bézier para imanes estructurales, la 4º orden para laterales)
        # para que la trayectoria de alta resolución coincida con la del ranking.
        if is_struct_cand:
            lats, lons = CartesianGeometry.generate_3d_double_bezier(
                sp_ori_dict['Lat'], sp_ori_dict['Lon'], az_ori_clamped,
                sp_des_dict['Lat'], sp_des_dict['Lon'], az_des_clamped,
                mid_lat, mid_lon,
                t_split=t_split_cand,
                tension_factor=t_factor,
                num_points=max(50, int((direct_dist*1.5) / 25.0))
            )
        else:
            lats, lons = CartesianGeometry.generate_3d_bezier(
                sp_ori_dict['Lat'], sp_ori_dict['Lon'], az_ori_clamped,
                sp_des_dict['Lat'], sp_des_dict['Lon'], az_des_clamped,
                mid_lat, mid_lon, t_factor, num_points=max(50, int((direct_dist*1.5) / 25.0))
            )
        
        try:
            # Inject_kinematics actúa como corrector adaptativo local
            traj_df = physics_eval.inject_kinematics(lats, lons)
            epd, epd_arr, carpet_arr = pop_model.calculate_total_exposure(traj_df)
            tel = physics_eval.evaluate_telemetry(traj_df, epd, epd_arr, carpet_arr)

            # --- Punto 1: cobertura de aborto de la cápsula de rescate ---
            if abort_analyzer is not None:
                try:
                    abort_m = abort_analyzer.evaluate(traj_df)
                    safe, abort_err = abort_safety_verdict(abort_m)
                    abort_m["Abort_IsSafe"] = safe
                    abort_m["Abort_Penalty"] = abort_err   # 0 si segura; >0 si no
                    tel.update(abort_m)
                except Exception:
                    pass

            eval_trajectories[name] = traj_df
            telemetry_batch[name] = tel
        except Exception:
            pass

    if not telemetry_batch:
        raise ValueError("Ninguna de las rutas seleccionadas logró procesarse físicamente.")

    optimizer = MultiObjectiveOptimizer(w_pop=w_pop, w_heat=w_heat, w_energy=w_fuel, w_time=w_time,
                                        w_abort=w_abort, abort_penalty_scale=abort_penalty_scale)
    ranked = optimizer.rank_routes(telemetry_batch)
    
    # Evaluar si existen rutas 100% válidas.
    # El ranking ya las tiene ordenadas priorizando primero las válidas y luego las "menos inválidas"
    valid_count = sum(1 for name, _ in ranked if telemetry_batch[name]['IsValid'])
    
    if valid_count == 0:
        warnings.warn("Atención: Ninguna de las 150 rutas cumplió todos los límites tras la corrección. Mostrando las 5 rutas más cercanas a ser viables.")
    elif valid_count < 5:
        warnings.warn(f"Atención: Sólo {valid_count} rutas cumplieron todos los límites. Rellenando el Top 5 con las más cercanas.")
        
    top_5 = ranked[:min(5, len(ranked))]

    if is_door:
        ground_track_ori = [(lat_o, lon_o), (sp_ori_dict['Lat'], sp_ori_dict['Lon'])]
        ground_track_des = [(sp_des_dict['Lat'], sp_des_dict['Lon']), (lat_d, lon_d)]
    else:
        ground_track_ori, ground_track_des = None, None

    visualizer = MissionVisualizer(temp_dir)
    map_html_path = visualizer.create_3d_map(top_5, eval_trajectories, telemetry_batch, sp_ori_dict, sp_des_dict, ground_track_ori, ground_track_des)
    dash_html_path = visualizer.create_dashboard(top_5, eval_trajectories, telemetry_batch)

    # ────────────────────────────────────────────────────────────────────────
    # DEBUG HTML
    # ────────────────────────────────────────────────────────────────────────
    try:
        debug_path = os.path.join(temp_dir, "debug_all_routes.html")
        _generate_debug_routes_html(
            candidates, best_candidates, top_5, telemetry_batch,
            sp_ori_dict, sp_des_dict,
            w_pop, w_heat, w_fuel, w_time,
            direct_dist, debug_path
        )
        print(f"[DEBUG] Visualización de todas las rutas: {debug_path}")
    except Exception as e:
        warnings.warn(f"No se pudo generar el HTML de debug: {e}")

    return top_5, telemetry_batch, eval_trajectories, map_html_path, dash_html_path, direct_dist


def _generate_debug_routes_html(candidates, best_candidates, top_5, telemetry_batch,
                                 sp_ori_dict, sp_des_dict,
                                 w_pop, w_heat, w_fuel, w_time,
                                 direct_dist, output_path):
    import json

    sel_keys = set()
    for cand in best_candidates:
        sel_keys.add((round(cand['lat'], 4), round(cand['lon'], 4),
                      round(cand['tension'], 4),
                      round(cand.get('t_split', 0.5), 4)))

    top5_names = set(name for name, _ in top_5)

    routes_data = []
    for c in candidates:
        key = (round(c['lat'], 4), round(c['lon'], 4),
               round(c['tension'], 4),
               round(c.get('t_split', 0.5), 4))
        is_selected = key in sel_keys
        traj_name = f"Route_[{c['lat']:.0f},{c['lon']:.0f}]_T{c['tension']:.2f}_S{c.get('t_split', 0.5):.2f}"
        is_top5 = traj_name in top5_names
        
        fail_reasons = []
        is_physically_valid = False
        if traj_name in telemetry_batch:
            tel = telemetry_batch[traj_name]
            fail_reasons = tel.get('Fail_Reasons', [])
            is_physically_valid = tel.get('IsValid', False)
        elif is_selected:
            fail_reasons = ["Crasheo Dinámico Matemático (Curvatura imposible)"]

        routes_data.append({
            'lats': c['debug_lats'],
            'lons': c['debug_lons'],
            'az_salida': round(c['az_salida'], 1),
            'tension': round(c['tension'], 2),
            'mid_lat': round(c['lat'], 2),
            'mid_lon': round(c['lon'], 2),
            'score': round(c['score'], 2),
            'norm_dist': round(c['norm_dist'], 3),
            'pop_penalty': round(c['pop_penalty'], 1),
            'land_penalty': int(c['land_penalty']),
            'selected': is_selected,
            'top5': is_top5,
            'is_physically_valid': is_physically_valid,
            'fail_reasons': fail_reasons
        })

    routes_data.sort(key=lambda r: r['score'])

    info = {
        'origin_name': sp_ori_dict.get('Name', 'Origin'),
        'origin_lat': sp_ori_dict['Lat'],
        'origin_lon': sp_ori_dict['Lon'],
        'dest_name': sp_des_dict.get('Name', 'Destination'),
        'dest_lat': sp_des_dict['Lat'],
        'dest_lon': sp_des_dict['Lon'],
        'direct_dist': round(direct_dist, 1),
        'w_pop': w_pop, 'w_heat': w_heat, 'w_fuel': w_fuel, 'w_time': w_time,
        'total_routes': len(routes_data),
        'selected_count': sum(1 for r in routes_data if r['selected']),
        'top5_count': sum(1 for r in routes_data if r['top5']),
    }

    html = """<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>DEBUG - Todas las rutas evaluadas</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
body { font-family: -apple-system, system-ui, sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; }
.header { padding: 16px 24px; background: #1e293b; border-bottom: 1px solid #334155; }
.header h1 { margin: 0 0 8px 0; font-size: 18px; }
.header .meta { font-size: 13px; color: #94a3b8; }
.header .legend { margin-top: 12px; font-size: 12px; }
.legend span { margin-right: 16px; }
.dot { display: inline-block; width: 12px; height: 3px; vertical-align: middle; margin-right: 4px; }
.controls { padding: 12px 24px; background: #1e293b; border-bottom: 1px solid #334155;
           display: flex; gap: 16px; flex-wrap: wrap; align-items: center; font-size: 13px; }
.controls label { display: flex; flex-direction: column; gap: 4px; }
.controls select, .controls input { background: #0f172a; color: #e2e8f0;
                                   border: 1px solid #334155; padding: 4px 8px;
                                   border-radius: 4px; font-size: 13px; }
.controls button { background: #3b82f6; color: white; border: none; padding: 6px 12px;
                  border-radius: 4px; cursor: pointer; font-size: 13px; }
.controls button:hover { background: #2563eb; }
.layout { display: grid; grid-template-columns: 1fr 360px; gap: 0; height: calc(100vh - 180px); }
#map { width: 100%; height: 100%; }
.sidebar { background: #1e293b; border-left: 1px solid #334155; overflow-y: auto; padding: 0; }
.route-row { padding: 10px 14px; border-bottom: 1px solid #334155; cursor: pointer;
            font-size: 12px; transition: background 0.1s; }
.route-row:hover { background: #334155; }
.route-row.active { background: #1e40af; }
.route-row.selected-mark { border-left: 3px solid #f59e0b; }
.route-row.top5-mark { border-left: 3px solid #10b981; }
.route-row.invalid-mark { opacity: 0.6; }
.route-row .title { font-weight: 600; margin-bottom: 4px; }
.route-row .stats { color: #94a3b8; font-size: 11px; line-height: 1.5; }
.badge { display: inline-block; padding: 1px 6px; border-radius: 3px; font-size: 10px;
        margin-left: 4px; font-weight: 600; vertical-align: top;}
.badge.sel { background: #f59e0b; color: #000; }
.badge.t5 { background: #10b981; color: #000; }
.badge.invalida { background: #ef4444; color: #fff; }
</style></head>
<body>
<div class="header">
  <h1>DEBUG - Todas las rutas evaluadas por el escáner</h1>
  <div class="meta" id="info"></div>
  <div class="legend">
    <span><span class="dot" style="background: #475569; height: 1px;"></span> Descartada Temprano</span>
    <span><span class="dot" style="background: #f59e0b;"></span> Entró al Evaluador Físico</span>
    <span><span class="dot" style="background: #10b981;"></span> Top 5 final</span>
    <span><span class="dot" style="background: #ef4444;"></span> Inválida por Físicas</span>
  </div>
</div>
<div class="controls">
  <label>Mostrar
    <select id="show-mode">
      <option value="all">Todas las rutas</option>
      <option value="selected">Solo seleccionadas (top 150)</option>
      <option value="top5">Solo top 5 final</option>
      <option value="best150">Mejores 150 por score</option>
    </select>
  </label>
  <label>Filtrar por azimut
    <select id="filter-az"><option value="">Todos</option></select>
  </label>
  <label>Filtrar por tensión
    <select id="filter-t"><option value="">Todas</option></select>
  </label>
  <button id="reset-btn">Reset</button>
  <span style="margin-left: auto; color: #94a3b8;" id="visible-count"></span>
</div>
<div class="layout">
  <div id="map"></div>
  <div class="sidebar" id="sidebar"></div>
</div>
<script>
const ROUTES = __ROUTES_JSON__;
const INFO = __INFO_JSON__;

document.getElementById('info').innerHTML =
  `<b>${INFO.origin_name}</b> (${INFO.origin_lat.toFixed(2)}, ${INFO.origin_lon.toFixed(2)}) ` +
  `→ <b>${INFO.dest_name}</b> (${INFO.dest_lat.toFixed(2)}, ${INFO.dest_lon.toFixed(2)}) ` +
  `· GC: ${INFO.direct_dist} km · ` +
  `Pesos: pop=${INFO.w_pop} heat=${INFO.w_heat} fuel=${INFO.w_fuel} time=${INFO.w_time} · ` +
  `${INFO.total_routes} rutas evaluadas · ${INFO.selected_count} probadas físicamente · ${INFO.top5_count} en top 5`;

const azs = [...new Set(ROUTES.map(r => r.az_salida))].sort((a,b) => a-b);
const ts = [...new Set(ROUTES.map(r => r.tension))].sort((a,b) => a-b);
const azSel = document.getElementById('filter-az');
const tSel = document.getElementById('filter-t');
azs.forEach(a => { const o = document.createElement('option'); o.value = a; o.textContent = a + '°'; azSel.appendChild(o); });
ts.forEach(t => { const o = document.createElement('option'); o.value = t; o.textContent = t.toFixed(2); tSel.appendChild(o); });

let activeIdx = -1;

// Inserta null en lat/lon donde la ruta cruza el antimeridiano (±180°).
// Sin esto, Plotly dibuja una línea horizontal al revés en mapas planos 2D.
function splitAntimeridian(lats, lons) {
  const outLats = [lats[0]], outLons = [lons[0]];
  for (let i = 1; i < lats.length; i++) {
    const dlon = lons[i] - lons[i - 1];
    if (Math.abs(dlon) > 180) {
      outLats.push(null); outLons.push(null);
    }
    outLats.push(lats[i]); outLons.push(lons[i]);
  }
  return { lats: outLats, lons: outLons };
}

function getVisibleRoutes() {
  const mode = document.getElementById('show-mode').value;
  const azFilter = document.getElementById('filter-az').value;
  const tFilter = document.getElementById('filter-t').value;
  let filtered = ROUTES.map((r, i) => ({...r, originalIdx: i}));
  if (mode === 'selected') filtered = filtered.filter(r => r.selected);
  else if (mode === 'top5') filtered = filtered.filter(r => r.top5);
  else if (mode === 'best150') filtered = filtered.slice(0, 150);
  if (azFilter !== '') filtered = filtered.filter(r => r.az_salida == azFilter);
  if (tFilter !== '') filtered = filtered.filter(r => r.tension == tFilter);
  return filtered;
}

function renderMap() {
  const visible = getVisibleRoutes();
  const traces = [];

  visible.forEach((r, idx) => {
    let color = '#475569', width = 0.8, opacity = 0.45;
    if (r.selected && !r.is_physically_valid) { color = '#7f1d1d'; width = 0.8; opacity = 0.3; }
    else if (r.selected) { color = '#f59e0b'; width = 1.4; opacity = 0.85; }
    
    if (r.top5) { color = '#10b981'; width = 2.2; opacity = 1.0; }
    if (idx === activeIdx) { color = '#3b82f6'; width = 3; opacity = 1.0; }
    const { lats: splitLats, lons: splitLons } = splitAntimeridian(r.lats, r.lons);
    traces.push({
      type: 'scattergeo', mode: 'lines',
      lat: splitLats, lon: splitLons,
      line: { color, width },
      opacity, hoverinfo: 'skip', showlegend: false,
      customdata: [r.originalIdx],
    });
  });

  traces.push({
    type: 'scattergeo', mode: 'markers+text',
    lat: [INFO.origin_lat, INFO.dest_lat],
    lon: [INFO.origin_lon, INFO.dest_lon],
    marker: { size: 12, color: ['#22d3ee', '#a78bfa'] },
    text: [INFO.origin_name, INFO.dest_name],
    textposition: 'top center',
    textfont: { color: '#e2e8f0', size: 11 },
    showlegend: false, hoverinfo: 'text',
  });

  const layout = {
    geo: {
      projection: { type: 'natural earth' },
      showland: true, landcolor: '#1e293b',
      showcountries: true, countrycolor: '#334155',
      showocean: true, oceancolor: '#0f172a',
      bgcolor: '#0f172a', framecolor: '#334155',
    },
    paper_bgcolor: '#0f172a',
    margin: { l: 0, r: 0, t: 0, b: 0 },
    showlegend: false,
  };

  Plotly.newPlot('map', traces, layout, { displayModeBar: false, responsive: true });
  document.getElementById('visible-count').textContent = `${visible.length} rutas visibles`;
  renderSidebar(visible);
}

function renderSidebar(visible) {
  const sb = document.getElementById('sidebar');
  sb.innerHTML = '';
  visible.slice(0, 200).forEach((r, idx) => {
    const div = document.createElement('div');
    div.className = 'route-row';
    if (r.selected && !r.is_physically_valid) div.classList.add('invalid-mark');
    else if (r.selected) div.classList.add('selected-mark');
    if (r.top5) div.classList.add('top5-mark');
    if (idx === activeIdx) div.classList.add('active');
    
    let badges = '';
    if (r.top5) badges += '<span class="badge t5">TOP5</span>';
    else if (r.selected && !r.is_physically_valid) badges += '<span class="badge invalida">INVÁLIDA</span>';
    else if (r.selected) badges += '<span class="badge sel">SEL</span>';

    let failText = (r.selected && r.fail_reasons.length > 0) ? `<br><span style="color:#ef4444; font-weight:bold;">⚠️ Motivos fallo: ${r.fail_reasons.join(', ')}</span>` : '';

    div.innerHTML = `
      <div class="title">#${idx+1} · az=${r.az_salida}° · t=${r.tension}${badges}</div>
      <div class="stats">
        score geómetrico: ${r.score.toLocaleString()}<br>
        ratio: ${r.norm_dist} · pop_pen: ${r.pop_penalty} · land_pen: ${r.land_penalty}<br>
        imán: (${r.mid_lat}, ${r.mid_lon})
        ${failText}
      </div>`;
    div.addEventListener('click', () => { activeIdx = idx; renderMap(); });
    sb.appendChild(div);
  });
  if (visible.length > 200) {
    const more = document.createElement('div');
    more.className = 'route-row';
    more.style.color = '#64748b';
    more.textContent = `... y ${visible.length - 200} más`;
    sb.appendChild(more);
  }
}

document.getElementById('show-mode').addEventListener('change', () => { activeIdx = -1; renderMap(); });
document.getElementById('filter-az').addEventListener('change', () => { activeIdx = -1; renderMap(); });
document.getElementById('filter-t').addEventListener('change', () => { activeIdx = -1; renderMap(); });
document.getElementById('reset-btn').addEventListener('click', () => {
  document.getElementById('show-mode').value = 'all';
  document.getElementById('filter-az').value = '';
  document.getElementById('filter-t').value = '';
  activeIdx = -1; renderMap();
});

renderMap();
</script>
</body></html>
"""
    html = html.replace('__ROUTES_JSON__', json.dumps(routes_data))
    html = html.replace('__INFO_JSON__', json.dumps(info))

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)

if __name__ == "__main__":
    origin_coords = (34.632, -120.613) 
    dest_coords = (-34.53, 20.25)    
    print("--- INICIANDO TEST CLI ---")
    sp_ori = {'Name': 'Vandenberg SFB', 'Lat': origin_coords[0], 'Lon': origin_coords[1], 'Min_Azimuth': 130.0, 'Max_Azimuth': 330.0}
    sp_des = {'Name': 'Overberg', 'Lat': dest_coords[0], 'Lon': dest_coords[1], 'Min_Azimuth': 86.0, 'Max_Azimuth': 279.0}
    import tempfile
    try:
        top_5, telemetry, eval_traj, map_path, dash_path, d_orto = run_full_analysis(sp_ori, sp_des, origin_coords[0], origin_coords[1], dest_coords[0], dest_coords[1], False, tempfile.gettempdir())
        print(f"\n[ÉXITO] Mejor ruta: {top_5[0][0]} con EPD {telemetry[top_5[0][0]]['Population_Disturbance']:.0f}")
    except Exception as e:
        print(f"\n[FALLO FATAL] {e}")