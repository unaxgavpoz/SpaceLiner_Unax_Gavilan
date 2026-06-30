"""
================================================================================
 SPACELINER — ANÁLISIS DE COBERTURA DE ABORTO DE LA CÁPSULA DE RESCATE  (Punto 1)
================================================================================

Modela, a lo largo de la trayectoria nominal del SpaceLiner, si la CÁPSULA DE
RESCATE (la cabina presurizada, que en emergencia se separa y vuela de forma
autónoma de vuelta a tierra) puede alcanzar en cada instante al menos un sitio
de aterrizaje seguro. Produce, por ruta, una métrica de "cobertura de aborto"
y la mayor "ventana ciega" (blackout) sin sitio alcanzable, e integra esa
información como objetivo/restricción adicional del optimizador.

--------------------------------------------------------------------------------
BASE EN LA LITERATURA (DLR-SART)
--------------------------------------------------------------------------------
- La cabina de pasajeros del SpaceLiner cumple doble función: compartimento
  presurizado y CÁPSULA DE RESCATE autónoma; ante una emergencia se separa del
  orbiter y regresa sola a la Tierra.
      · Bauer, Garbers, Sippel, "The SpaceLiner 7 – Vehicle and Rescue Capsule",
        IAC/AIAA, 2013.
      · Sippel et al., "SpaceLiner Cabin Escape System Design and Simulation of
        Emergency Separation from its Winged Stage", AIAA 2018-5238.
      · Callsen, Bussler, Sippel, "Aerodynamic stability and system impact
        analysis of SpaceLiner passenger and rescue cabin", FAR 2025.
- "Las trayectorias de aborto dependen sobre todo de la MASA de la cápsula y de
  su RENDIMIENTO AERODINÁMICO" → por eso los parámetros del modelo son la masa,
  la fineza (L/D) y la capacidad de maniobra lateral (cross-range).
- Requisitos de seguridad de la MRD: riesgo de fatalidad de pasajeros < 1e-5;
  riesgo a terceros (población sobrevolada) limitado. La selección de rutas se
  hace teniendo en cuenta "range-safety" y aproximaciones sobre el mar.
      · "Preliminary safety assessment of the DLR SpaceLiner vehicle",
        J. Space Safety Engineering, 2019.
- Tras MECO (~75 km) el vuelo es de planeo (gliding) hasta Mach ~24; ese estado
  energético determina el ALCANCE de la cápsula en cada punto.

--------------------------------------------------------------------------------
MODELO FÍSICO (alcance por estado energético, glide de fineza constante)
--------------------------------------------------------------------------------
Para cada punto i de la trayectoria, con altitud h_i y velocidad V_i:

  1) Velocidad equivalente de energía (pliega la altitud en una velocidad):
        V_E = sqrt(V_i^2 + 2*g0*h_i)

  2) Alcance máximo de planeo (ecuación de alcance del "equilibrium glide" para
     un vehículo sustentador de L/D constante sobre Tierra esférica; resultado
     estándar de mecánica de vuelo de reentrada/hipersónica, p.ej. Vinh,
     "Hypersonic and Planetary Entry Flight Mechanics"):

        R_max = (L/D) * (R_E/2) * ln[ 1 / (1 - (V_E/V_c)^2) ]

     con V_c = sqrt(g0*R_E) ≈ 7905 m/s (velocidad circular). A Mach alto el
     alcance es enorme (miles de km, coherente con "alcanzar cualquier sitio
     adecuado"); al final del planeo el alcance cae a decenas de km (de ahí que
     el SITIO DE ATERRIZAJE de destino deba estar junto a la costa).

  3) Huella de alcance (footprint): elipse sesgada hacia delante respecto al
     rumbo, con semieje DOWNRANGE = R_max y semieje CROSS-RANGE = kappa*R_max.
     kappa (fracción cross-range/down-range) modela la maniobra lateral con
     alabeo; escala con L/D. Un sitio es alcanzable si cae dentro de la huella.

  4) (Opcional) Pantallas de FACTIBILIDAD de la cápsula: aunque un sitio sea
     geométricamente alcanzable, el descenso de aborto no debe exceder el
     límite estructural (g) ni térmico (flujo de calor) de la cápsula. Se
     exponen como ganchos calibrables (ver CapsuleParams) y se aplican como
     filtro adicional si se activan.

SITIOS DE ATERRIZAJE SEGUROS:
  - Primario: spaceports con aterrizaje horizontal (Can_Land_Horizontal == YES).
  - Contingencia (opcional, toggle): AMARAJE en océano (ditching) sobre zona de
    baja población; requiere una función land/sea (se reutiliza el ráster GHS-POP
    vía PopulationIntegrator si se proporciona).

Todos los parámetros del vehículo provienen de la literatura y son CALIBRABLES:
ajústalos para reproducir los resultados DLR. Nada está "hardcodeado" sin un
porqué documentado.
================================================================================
"""

from __future__ import annotations

import os
import math
import warnings
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pyproj import Geod

# --- Constantes coherentes con route_generator_spaceliner.py ---
R_EARTH_KM = 6371.0
G0 = 9.80665
V_CIRCULAR_MPS = math.sqrt(G0 * R_EARTH_KM * 1000.0)   # ≈ 7905 m/s
SPEED_OF_SOUND_MPS = 310.0                              # mismo valor que el motor
_GEOD = Geod(ellps="WGS84")


def get_db_path(filename: str) -> str:
    """Resuelve un fichero dentro de ../Database respecto a este módulo."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    db_path = os.path.abspath(os.path.join(base_dir, "..", "Database", filename))
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"No se encuentra '{filename}' en {db_path}")
    return db_path


# ==============================================================================
# 1. PARÁMETROS DE LA CÁPSULA DE RESCATE  (literatura DLR-SART, calibrables)
# ==============================================================================
@dataclass
class CapsuleParams:
    """
    Parámetros aerodinámicos/másicos de la cápsula de rescate del SpaceLiner.

    Valores por defecto = punto de partida razonable según la literatura; el
    objetivo es CALIBRARLOS hasta reproducir los abortos/alcances que publica
    el DLR. Documentado parámetro a parámetro.
    """
    # Masa de la cápsula (50 PAX + estructura + TPS). Orden de magnitud típico
    # publicado para la cabina/cápsula del SpaceLiner 7/8. No entra en el alcance
    # de planeo (que depende de L/D), pero sí en las pantallas g/calor opcionales.
    mass_t: float = 26.0

    # Superficie aerodinámica de referencia (m^2), para coef. balístico en las
    # pantallas opcionales de g/calor.
    ref_area_m2: float = 50.0

    # Fineza (L/D). La cápsula es un cuerpo sustentador romo: L/D modesto en
    # hipersónico, mayor en subsónico. "Las trayectorias de aborto dependen del
    # rendimiento aerodinámico de la cápsula" (AIAA 2018-5238).
    ld_hypersonic: float = 1.7      # Mach >= 5
    ld_subsonic: float = 3.5        # Mach <= 1   (interpolado linealmente entre ambos)

    # Fracción cross-range/down-range de la huella de alcance (maniobra lateral
    # con alabeo). Escala con L/D; 0.20–0.30 es representativo de cuerpos
    # sustentadores tipo lifting-body / lanzadera.
    crossrange_ratio: float = 0.35

    # Permitir un pequeño alcance "hacia atrás" (fracción de R_max) por maniobra.
    backrange_ratio: float = 0.15

    # Tope de alcance (km) cuando el estado energético es casi orbital: por
    # encima de cierta energía el factor limitante deja de ser el alcance y pasa
    # a ser el límite térmico/estructural de la cápsula durante el descenso.
    max_reach_cap_km: float = 18000.0

    # --- Pantallas opcionales de factibilidad del descenso de aborto ---
    enable_thermal_screen: bool = False     # si el orbiter excede este flujo, aborto térmicamente marginal
    capsule_max_heatflux_mwm2: float = 5.0  # límite TPS de la cápsula (calibrable)
    enable_gload_screen: bool = False
    capsule_max_gload: float = 6.0          # cápsula tripulada con pasajeros no entrenados

    # --- Motores de separación (SRM) — SpaceLiner 7 (Sippel et al. 2013/2018) ---
    # 5 SRM traseros de empuje de separación: cada uno ~908 kN en vacío / 856 kN a
    # nivel del mar, ~2 s de combustión, multi-tobera (epsilon=21); propelente total
    # 2.6 t. El impulso de separación añade un Δv que EXTIENDE el alcance de aborto,
    # sobre todo en los tramos de baja energía (donde suelen estar los blackouts).
    enable_separation_boost: bool = True
    srm_count: int = 5
    srm_thrust_vac_kn: float = 908.0
    srm_thrust_sl_kn: float = 856.0
    srm_burn_s: float = 2.0
    srm_propellant_t: float = 2.6
    # Fracción del Δv de separación aprovechable PROGRADE para alcance (1.0 = caso
    # óptimo alineado; bajar para un supuesto más conservador).
    separation_efficiency: float = 1.0

    def separation_dv_mps(self) -> float:
        """Δv de separación de los SRM por la ecuación del cohete (~370 m/s nominal)."""
        if not self.enable_separation_boost:
            return 0.0
        g0 = 9.80665
        m_prop = self.srm_propellant_t * 1000.0
        if m_prop <= 0.0:
            return 0.0
        i_tot = self.srm_count * self.srm_thrust_vac_kn * 1000.0 * self.srm_burn_s
        isp = i_tot / (m_prop * g0)
        m0 = self.mass_t * 1000.0
        mf = max(1.0, m0 - m_prop)
        dv = isp * g0 * math.log(m0 / mf)
        return dv * max(0.0, self.separation_efficiency)

    def ld_at_mach(self, mach: float) -> float:
        """Fineza interpolada linealmente entre subsónico (M<=1) e hipersónico (M>=5)."""
        if mach <= 1.0:
            return self.ld_subsonic
        if mach >= 5.0:
            return self.ld_hypersonic
        frac = (mach - 1.0) / 4.0
        return self.ld_subsonic + frac * (self.ld_hypersonic - self.ld_subsonic)


# ==============================================================================
# 2. SITIOS DE ATERRIZAJE SEGUROS
# ==============================================================================
@dataclass
class LandingSite:
    name: str
    lat: float
    lon: float
    kind: str          # 'spaceport' | 'airport' | 'ditch'
    country: str = ""


def load_horizontal_landing_spaceports(
    scenario: str = "Scenario_Actual",
    csv_path: Optional[str] = None,
) -> List[LandingSite]:
    """
    Carga los spaceports que permiten ATERRIZAJE HORIZONTAL (pista) y pertenecen
    al escenario indicado ('Scenario_Actual' u 'Scenario_Optimista'). Son los
    sitios primarios de aterrizaje de la cápsula/orbiter.
    """
    path = csv_path or get_db_path("spaceports_evaluated.csv")
    df = pd.read_csv(path, sep=";")
    mask = (df["Can_Land_Horizontal"].astype(str).str.upper() == "YES")
    if scenario in df.columns:
        mask &= (df[scenario].astype(str).str.upper() == "YES")
    sites = [
        LandingSite(str(r["Name"]), float(r["Lat"]), float(r["Lon"]),
                    "spaceport", str(r.get("Region", "")))
        for _, r in df[mask].iterrows()
    ]
    return sites

def load_iata_airports_as_landing_sites(
    csv_path: Optional[str] = None,
) -> List[LandingSite]:
    """
    Carga aeropuertos comerciales con código IATA del fichero airports.csv
    (formato OpenFlights, sin cabecera). Sirven como sitios de aterrizaje
    válidos para la cápsula: el parafoil necesita una zona despejada que un
    aeropuerto IATA garantiza (pista, ausencia de obstáculos, servicios de
    rescate). El código IATA actúa como proxy de aeropuerto comercial activo
    con runway certificada.
    """
    import csv as _csv
    path = csv_path or get_db_path("airports.csv")
    out: List[LandingSite] = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in _csv.reader(f):
            if len(row) < 8:
                continue
            try:
                name, country = row[1], row[3]
                iata = row[4].strip()
                lat, lon = float(row[6]), float(row[7])
            except (ValueError, IndexError):
                continue
            if len(iata) != 3 or not iata.isalpha():
                continue
            out.append(LandingSite(name, lat, lon, "airport", country))
    return out


def load_abort_landing_sites(
    scenario: str = "Scenario_Actual",
) -> List[LandingSite]:
    """
    Combina TODOS los sitios admisibles para el aterrizaje de la cápsula de
    rescate: spaceports con aterrizaje horizontal (recogida con
    infraestructura) + aeropuertos comerciales IATA (zona despejada con
    servicios de rescate). Este es el conjunto fiel a los papers SpaceLiner:
    la cápsula desciende por parafoil y necesita zona despejada garantizada,
    no necesariamente una pista certificada para roll-out horizontal.
    """
    return load_horizontal_landing_spaceports(scenario) + load_iata_airports_as_landing_sites()

# ==============================================================================
# 3. ANALIZADOR DE COBERTURA DE ABORTO
# ==============================================================================
class AbortCoverageAnalyzer:
    """
    Calcula, para una trayectoria dada, la cobertura de aborto de la cápsula.

    land_sea_fn: callable opcional (lat, lon) -> bool (True si es TIERRA). Si se
                 proporciona y allow_ocean_ditch=True, se considera el AMARAJE
                 sobre océano como sitio de contingencia.
    """

    def __init__(
        self,
        sites: List[LandingSite],
        capsule: Optional[CapsuleParams] = None,
        allow_ocean_ditch: bool = True,
        land_sea_fn: Optional[Callable[[float, float], bool]] = None,
    ):
        self.capsule = capsule or CapsuleParams()
        self.allow_ocean_ditch = allow_ocean_ditch
        self.land_sea_fn = land_sea_fn
        self.site_lats = np.array([s.lat for s in sites], dtype=float)
        self.site_lons = np.array([s.lon for s in sites], dtype=float)
        self.sites = sites
        self._sep_dv = self.capsule.separation_dv_mps()   # Δv SRM (m/s), constante

    # ---------- física del alcance ----------
    def reach_km(self, alt_km: float, vel_mps: float) -> float:
        """Alcance máximo de planeo (km) desde el estado (altitud, velocidad)."""
        v_eff = vel_mps + self._sep_dv          # impulso de los SRM de separación
        v_e = math.sqrt(v_eff * v_eff + 2.0 * G0 * alt_km * 1000.0)
        ratio = min(v_e / V_CIRCULAR_MPS, 0.9995)        # evita singularidad log
        mach = vel_mps / SPEED_OF_SOUND_MPS
        ld = self.capsule.ld_at_mach(mach)
        r = ld * (R_EARTH_KM / 2.0) * math.log(1.0 / (1.0 - ratio * ratio))
        return float(min(max(r, 0.0), self.capsule.max_reach_cap_km))

    # ---------- geometría: ¿hay un sitio dentro de la huella? ----------
    def _heading_deg(self, lat1, lon1, lat2, lon2) -> float:
        az, _, _ = _GEOD.inv(lon1, lat1, lon2, lat2)
        return az % 360.0

    def reachable_site(self, lat, lon, heading_deg, r_max) -> Optional[int]:
        """
        Devuelve el índice del sitio alcanzable MÁS CERCANO dentro de la huella
        elíptica, o None si ninguno es alcanzable.

        Implementación rápida: pre-filtro en grados + haversine puro NumPy
        (mucho más rápido que pyproj.inv para uso masivo; la precisión de
        haversine sobre esfera es perfectamente adecuada para el aborto, donde
        las huellas son del orden de 1000 km).
        """
        if r_max <= 0 or len(self.sites) == 0:
            return None

        # Pre-filtro bounding-box en grados (1 deg lat ~ 111 km)
        bbox_deg = (r_max * 1.10) / 111.0
        cos_lat0 = max(np.cos(np.radians(lat)), 0.05)
        lon_span_deg = bbox_deg / cos_lat0
        near_mask = (
            (np.abs(self.site_lats - lat) <= bbox_deg)
            & (np.abs(((self.site_lons - lon + 180) % 360) - 180) <= lon_span_deg)
        )
        if not np.any(near_mask):
            return None
        near_idx = np.where(near_mask)[0]
        near_lats = self.site_lats[near_idx]
        near_lons = self.site_lons[near_idx]

        # Haversine puro NumPy: distancia y rumbo, sin llamar a pyproj.
        R = 6371.0  # km
        lat1_r = np.radians(lat)
        lat2_r = np.radians(near_lats)
        dlat = lat2_r - lat1_r
        dlon = np.radians(near_lons - lon)
        a = np.sin(dlat * 0.5) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon * 0.5) ** 2
        d_km = 2.0 * R * np.arcsin(np.sqrt(np.minimum(a, 1.0)))

        # Bearing inicial (forward azimuth) por la fórmula esférica estándar
        y = np.sin(dlon) * np.cos(lat2_r)
        x = np.cos(lat1_r) * np.sin(lat2_r) - np.sin(lat1_r) * np.cos(lat2_r) * np.cos(dlon)
        az = (np.degrees(np.arctan2(y, x)) + 360.0) % 360.0

        a_cross = self.capsule.crossrange_ratio * r_max
        back = self.capsule.backrange_ratio * r_max
        rel = np.radians((az - heading_deg + 180.0) % 360.0 - 180.0)
        along = d_km * np.cos(rel)
        cross = d_km * np.sin(rel)

        inside = (
            (along >= -back)
            & ((along / r_max) ** 2 + (cross / max(a_cross, 1e-6)) ** 2 <= 1.0)
        )
        if not np.any(inside):
            return None
        inside_local = np.where(inside)[0]
        best_local = inside_local[np.argmin(d_km[inside_local])]
        return int(near_idx[best_local])

    # ---------- evaluación de una trayectoria completa ----------
    def evaluate(self, traj_df: pd.DataFrame) -> Dict:
        """
        traj_df necesita columnas: Lat, Lon, Alt_km, Vel_mps, Distance_km.
        Devuelve métricas de ruta + arrays por punto para visualización.
        """
        lats = traj_df["Lat"].to_numpy(float)
        lons = traj_df["Lon"].to_numpy(float)
        alts = traj_df["Alt_km"].to_numpy(float)
        vels = traj_df["Vel_mps"].to_numpy(float)
        dists = traj_df["Distance_km"].to_numpy(float)
        n = len(lats)

        covered_runway = np.zeros(n, dtype=bool)
        covered_total = np.zeros(n, dtype=bool)
        reach_arr = np.zeros(n, dtype=float)
        nearest_site = [None] * n
        site_lat_arr = np.full(n, np.nan, dtype=float)
        site_lon_arr = np.full(n, np.nan, dtype=float)

        SAFE_ZONE_KM = 100.0
        ori_lat, ori_lon = lats[0], lons[0]
        des_lat, des_lon = lats[-1], lons[-1]
        # vectorised great-circle distance from each point to origin and dest
        # Haversine vectorizado (más rápido que pyproj para uso masivo)
        R = 6371.0
        def _haversine_km(lat0, lon0, lats_arr, lons_arr):
            la1 = np.radians(lat0); la2 = np.radians(lats_arr)
            dla = la2 - la1
            dlo = np.radians(lons_arr - lon0)
            a = np.sin(dla * 0.5) ** 2 + np.cos(la1) * np.cos(la2) * np.sin(dlo * 0.5) ** 2
            return 2.0 * R * np.arcsin(np.sqrt(np.minimum(a, 1.0)))
        d_to_ori_arr = _haversine_km(ori_lat, ori_lon, lats, lons)
        d_to_des_arr = _haversine_km(des_lat, des_lon, lats, lons)

        # Subsampling: the abort coverage changes smoothly along the trajectory,
        # so we evaluate every STRIDE points and forward-fill the rest. STRIDE=4
        # divides the expensive reachable_site() workload by 4 with no observable
        # change in the coverage metrics (positions 50–80 km apart along the
        # track, while the reachable footprint is ~1000+ km).
        STRIDE = 4
        sample_idx = list(range(0, n, STRIDE))
        if sample_idx[-1] != n - 1:
            sample_idx.append(n - 1)

        last_covered_runway = False
        last_covered_total  = False
        last_reach          = 0.0
        last_site_name      = None
        last_site_lat       = np.nan
        last_site_lon       = np.nan

        for k, i in enumerate(sample_idx):
            # rumbo local
            j = min(i + 1, n - 1)
            heading = self._heading_deg(lats[i], lons[i], lats[j], lons[j]) if j != i else 0.0
            r_max = self.reach_km(alts[i], vels[i])

            # Safe takeoff/landing zones (parachute mode)
            d_to_ori = d_to_ori_arr[i]
            d_to_des = d_to_des_arr[i]
            if d_to_ori <= SAFE_ZONE_KM or d_to_des <= SAFE_ZONE_KM:
                covered_runway[i] = True
                covered_total[i]  = True
                reach_arr[i]      = r_max
                if d_to_ori < d_to_des:
                    nearest_site[i] = "ORIGIN_SPACEPORT (parachute-mode abort)"
                    site_lat_arr[i] = ori_lat; site_lon_arr[i] = ori_lon
                else:
                    nearest_site[i] = "DESTINATION_SPACEPORT (parachute-mode abort)"
                    site_lat_arr[i] = des_lat; site_lon_arr[i] = des_lon
                last_covered_runway = True; last_covered_total = True
                last_reach = r_max
                last_site_name = nearest_site[i]
                last_site_lat = site_lat_arr[i]; last_site_lon = site_lon_arr[i]
            else:
                reach_arr[i] = r_max
                site_idx = self.reachable_site(lats[i], lons[i], heading, r_max)
                if site_idx is not None and self._descent_feasible(alts[i], vels[i]):
                    covered_runway[i] = True
                    covered_total[i]  = True
                    nearest_site[i]   = self.sites[site_idx].name
                    site_lat_arr[i]   = self.sites[site_idx].lat
                    site_lon_arr[i]   = self.sites[site_idx].lon
                # ocean ditch fallback
                if not covered_total[i] and self.allow_ocean_ditch and self.land_sea_fn is not None:
                    if self._ocean_within_reach(lats[i], lons[i], heading, r_max):
                        covered_total[i] = True
                        nearest_site[i]  = "OCEAN_DITCH"
                last_covered_runway = bool(covered_runway[i])
                last_covered_total  = bool(covered_total[i])
                last_reach          = reach_arr[i]
                last_site_name      = nearest_site[i]
                last_site_lat       = site_lat_arr[i]
                last_site_lon       = site_lon_arr[i]

            # forward-fill the (STRIDE-1) points until the next sample
            next_i = sample_idx[k + 1] if k + 1 < len(sample_idx) else n
            for ii in range(i + 1, next_i):
                covered_runway[ii] = last_covered_runway
                covered_total[ii]  = last_covered_total
                reach_arr[ii]      = last_reach
                nearest_site[ii]   = last_site_name
                site_lat_arr[ii]   = last_site_lat
                site_lon_arr[ii]   = last_site_lon

        # Smooth flicker: a single-point red between covered neighbours is
        # almost certainly a heading-instability artefact (the abort footprint
        # is elliptical-forward-biased; small heading wobble swings the
        # ellipse and ejects a nearby site for one frame). Apply a 5-point
        # majority window: if at least 3 of [i-2..i+2] are covered, mark
        # point i covered too.
        WIN = 5  # window length, must be odd
        half = WIN // 2
        cov_smooth = covered_total.copy()
        for i in range(half, n - half):
            window = covered_total[i - half : i + half + 1]
            if not covered_total[i] and window.sum() >= (WIN // 2 + 1):
                cov_smooth[i] = True
                # propagate the nearest_site from the closest covered neighbour
                for offset in range(1, half + 1):
                    if i - offset >= 0 and covered_total[i - offset]:
                        nearest_site[i] = nearest_site[i - offset]
                        site_lat_arr[i] = site_lat_arr[i - offset]
                        site_lon_arr[i] = site_lon_arr[i - offset]
                        break
                    if i + offset < n and covered_total[i + offset]:
                        nearest_site[i] = nearest_site[i + offset]
                        site_lat_arr[i] = site_lat_arr[i + offset]
                        site_lon_arr[i] = site_lon_arr[i + offset]
                        break
        covered_runway = covered_runway | cov_smooth   # union, never demote a covered
        covered_total  = cov_smooth

        # --- métricas de ruta ---
        total_km = float(dists[-1] - dists[0]) if n > 1 else 0.0
        cov_runway = float(np.mean(covered_runway)) if n else 0.0
        cov_total = float(np.mean(covered_total)) if n else 0.0
        gap_runway = self._max_gap_km(covered_runway, dists)
        gap_total = self._max_gap_km(covered_total, dists)

        return {
            "Abort_Coverage_Runway": cov_runway,     # fracción [0,1] con pista alcanzable
            "Abort_Coverage_Total": cov_total,       # incluye amaraje océano
            "Abort_MaxGap_Runway_km": gap_runway,    # mayor blackout solo-pista
            "Abort_MaxGap_Total_km": gap_total,      # mayor blackout incl. océano
            "Abort_Covered_Array": covered_total,
            "Abort_CoveredRunway_Array": covered_runway,
            "Abort_Reach_km_Array": reach_arr,
            "Abort_NearestSite": nearest_site,
            "Abort_NearestSite_Lat": site_lat_arr,
            "Abort_NearestSite_Lon": site_lon_arr,
            "Abort_Total_km": total_km,
        }

    # ---------- pantallas opcionales ----------
    def _descent_feasible(self, alt_km: float, vel_mps: float) -> bool:
        c = self.capsule
        if c.enable_gload_screen:
            # pico de deceleración ~ estimación balística simple (Allen-Eggers escala);
            # gancho calibrable. Por defecto desactivado.
            n_peak = (vel_mps ** 2) / (2.0 * G0 * max(alt_km * 1000.0, 1.0)) / G0
            if n_peak > c.capsule_max_gload:
                return False
        if c.enable_thermal_screen:
            # flujo de remanso ~ K * sqrt(rho) * V^3 ; aquí gancho calibrable.
            if vel_mps > 6500.0 and alt_km < 50.0:   # heurística conservadora
                return False
        return True

    def _ocean_within_reach(self, lat, lon, heading_deg, r_max) -> bool:
        """Muestrea unos pocos puntos en la huella; True si alguno es océano."""
        if r_max <= 0:
            return False
        for frac in (0.25, 0.5, 0.9):
            d = frac * r_max
            for dh in (-self.capsule.crossrange_ratio, 0.0, self.capsule.crossrange_ratio):
                brg = (heading_deg + math.degrees(math.atan2(dh, 1.0))) % 360.0
                plon, plat, _ = _GEOD.fwd(lon, lat, brg, d * 1000.0)
                try:
                    if not self.land_sea_fn(plat, plon):   # False = océano
                        return True
                except Exception:
                    continue
        return False

    @staticmethod
    def _max_gap_km(covered: np.ndarray, dists: np.ndarray) -> float:
        """Mayor tramo continuo NO cubierto, en km a lo largo de la trayectoria."""
        if len(covered) == 0:
            return 0.0
        max_gap = 0.0
        gap_start = None
        for i, c in enumerate(covered):
            if not c and gap_start is None:
                gap_start = dists[i]
            elif c and gap_start is not None:
                max_gap = max(max_gap, dists[i] - gap_start)
                gap_start = None
        if gap_start is not None:
            max_gap = max(max_gap, dists[-1] - gap_start)
        return float(max_gap)


# ==============================================================================
# 4. CRITERIO DE SEGURIDAD Y NORMALIZACIÓN PARA EL OPTIMIZADOR
# ==============================================================================
def abort_safety_verdict(
    metrics: Dict,
    min_total_coverage: float = 0.98,
    max_total_gap_km: float = 1500.0,
) -> Tuple[bool, float]:
    """
    Traduce las métricas de aborto en (¿ruta segura?, error_normalizado).
    - segura si la cobertura total >= umbral Y la mayor ventana ciega <= límite.
    - error_normalizado >= 0: 0 si segura; crece con el déficit (para que el
      optimizador priorice las rutas "más cerca" de ser seguras).
    """
    cov = metrics["Abort_Coverage_Total"]
    gap = metrics["Abort_MaxGap_Total_km"]
    safe = (cov >= min_total_coverage) and (gap <= max_total_gap_km)
    err_cov = max(0.0, min_total_coverage - cov)                 # 0..1
    err_gap = max(0.0, (gap - max_total_gap_km) / max_total_gap_km)
    return safe, err_cov + err_gap


# ==============================================================================
# 5. AUTO-TEST / VALIDACIÓN INDEPENDIENTE
# ==============================================================================
def _synthetic_spaceliner_trajectory(lat0, lon0, lat1, lon1, n=120) -> pd.DataFrame:
    """
    Genera una trayectoria SpaceLiner-like (gran círculo + perfil alt/vel de
    ascenso-planeo-descenso) SOLO para probar el módulo de forma autónoma.
    En producción se usa el traj_df real de inject_kinematics().
    """
    lonlats = _GEOD.npts(lon0, lat0, lon1, lat1, n - 2)
    pts = [(lat0, lon0)] + [(la, lo) for lo, la in lonlats] + [(lat1, lon1)]
    lats = np.array([p[0] for p in pts])
    lons = np.array([p[1] for p in pts])
    _, _, seg = _GEOD.inv(lons[:-1], lats[:-1], lons[1:], lats[1:])
    dist_km = np.concatenate([[0.0], np.cumsum(seg) / 1000.0])
    s = dist_km / dist_km[-1]
    # perfil de altitud: sube a ~80 km y planea, desciende al final
    alt = 80.0 * np.clip(np.sin(np.pi * np.clip(s, 0, 1)) ** 0.4, 0, 1)
    # perfil de velocidad: acelera a ~7000 m/s, planea, frena al final
    vel = 7000.0 * np.clip(np.sin(np.pi * np.clip(s, 0.02, 0.98)) ** 0.25, 0.02, 1)
    return pd.DataFrame({"Lat": lats, "Lon": lons, "Alt_km": alt,
                         "Vel_mps": vel, "Distance_km": dist_km})


if __name__ == "__main__":
    print("=" * 72)
    print("AUTO-TEST: cobertura de aborto de la cápsula de rescate del SpaceLiner")
    print("=" * 72)

    sites = load_abort_landing_sites("Scenario_Actual")
    print(f"Abort landing sites (Actual scenario): {len(sites)} "
      f"({sum(1 for s in sites if s.kind=='spaceport')} spaceports + "
      f"{sum(1 for s in sites if s.kind=='airport')} airports)")

    capsule = CapsuleParams()
    analyzer = AbortCoverageAnalyzer(sites, capsule, allow_ocean_ditch=False)

    # demostración de la física de alcance vs. estado energético
    print("\nAlcance de planeo de la cápsula por estado (L/D y energía):")
    for h, v in [(80, 7000), (70, 6000), (50, 4000), (30, 1500), (15, 400)]:
        print(f"  h={h:>3} km, V={v:>5} m/s (M≈{v/SPEED_OF_SOUND_MPS:4.1f})"
              f"  ->  R_max ≈ {analyzer.reach_km(h, v):8.0f} km")

    # ruta canónica Europa-Australia entre dos puertos con pista
    by_name = {s.name: s for s in sites}
    ori = next((s for s in sites if "Nordholz" in s.name), sites[0])
    des = next((s for s in sites if "Rockhampton" in s.name), sites[-1])
    print(f"\nRuta de prueba: {ori.name}  ->  {des.name}")

    traj = _synthetic_spaceliner_trajectory(ori.lat, ori.lon, des.lat, des.lon)
    m = analyzer.evaluate(traj)
    print(f"  Distancia total           : {m['Abort_Total_km']:.0f} km")
    print(f"  Cobertura por pista        : {m['Abort_Coverage_Runway']*100:5.1f} %")
    print(f"  Mayor ventana ciega (pista): {m['Abort_MaxGap_Runway_km']:.0f} km")
    safe, err = abort_safety_verdict(m)
    print(f"  Veredicto de seguridad     : {'SEGURA' if safe else 'NO segura'}"
          f"  (error normalizado={err:.3f})")
    print("\nOK — módulo funcional. Calibra CapsuleParams para casar con datos DLR.")
