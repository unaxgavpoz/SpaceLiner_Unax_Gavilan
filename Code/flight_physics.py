"""
================================================================================
 SPACELINER — KERNEL FÍSICO DE ALTA FIDELIDAD  (atmósfera, q, calor, planeo)
================================================================================

Funciones físicas rigurosas para sustituir las heurísticas del motor de
trayectorias. Coherente con la metodología publicada por el DLR-SART y pensado
para que las trayectorias respeten sus límites y se parezcan a las que proponen.

QUÉ APORTA Y POR QUÉ (con base en la literatura DLR):
--------------------------------------------------------------------------------
1) ATMÓSFERA US STANDARD 1976 (en vez de rho = 1.225*exp(-h/8.5)).
   El DLR evalúa la densidad "según la US Standard Atmosphere". El modelo
   exponencial con escala 8.5 km SOBREESTIMA la densidad en la banda de planeo:

        h (km)   exp(-h/8.5)     US Std 1976     factor de error
          30      3.60e-02        1.84e-02          ~2.0x
          50      3.42e-03        1.03e-03          ~3.3x
          70      3.25e-04        8.28e-05          ~3.9x
          80      1.00e-04        1.85e-05          ~5.4x

   Como q y el flujo de calor dependen de rho, ese error del 200-500% deforma
   por completo el perfil de altitud y el comportamiento de los límites. Es la
   corrección física de mayor impacto.

2) PRESIÓN DINÁMICA  q = 0.5*rho*V^2.  Límite DLR: 40 kPa (en algunos estudios
   60 kPa por cargas estructurales).

3) FLUJO DE CALOR DE REMANSO (Chapman), con la MISMA constante calibrada de tu
   motor para no romper tu calibración: heat = K_CHAPMAN*sqrt(rho)*(V/1e4)^3.05
   [MW/m^2]. Con la atmósfera US Std da ~1.1-1.5 MW/m^2 en planeo, justo el
   rango que el DLR obtiene en sus rutas optimizadas.

4) PERFIL DE PLANEO EN EQUILIBRIO (equilibrium glide). El DLR describe que, tras
   el apagado (~80 km, ~7.4 km/s relativos, Mach>20), el vehículo realiza un
   "descenso planeado usando su alta L/D hipersónica" para maniobrar. En planeo
   de equilibrio la sustentación compensa el peso menos la fuerza centrífuga:

        L = 0.5*rho*V^2*S*CL = m*g*(1 - (V/V_c)^2)

   => fija la DENSIDAD (y por tanto la ALTITUD) para cada velocidad, dados la
   carga alar (W/S) y CL. Esto produce un perfil altitud-velocidad FÍSICO, en
   lugar de uno prescrito a mano. L/D de referencia del DLR: 3.5 a Mach 14.

REFERENCIAS: Sippel/Schwanekamp et al., "Feasible options for point-to-point
passenger transport with rocket propelled reusable launch vehicles", Acta
Astronautica 2023; CEAS Space Journal 2023 (s12567-023-00498-9); US Standard
Atmosphere 1976 (NOAA/NASA/USAF).
================================================================================
"""

from __future__ import annotations
import math
from typing import Tuple
import numpy as np

# --- constantes coherentes con route_generator_spaceliner.py ---
R_EARTH_KM = 6371.0
G0 = 9.80665
V_CIRCULAR_MPS = math.sqrt(G0 * R_EARTH_KM * 1000.0)   # ≈ 7905 m/s
SL_NOSE_RADIUS_M = 0.205
R_AIR = 287.05287                                       # J/(kg·K)
K_CHAPMAN = 20254.4 * math.sqrt(1.0 / 1.225) * ((1.0 / SL_NOSE_RADIUS_M) ** 0.5) * 0.01

# ==============================================================================
# 1. ATMÓSFERA US STANDARD 1976 (0 – 86 km geopotenciales)
# ==============================================================================
# Capas: (altitud_base_geopotencial_km, T_base_K, lapse_rate_K/km, P_base_Pa)
_LAYERS = [
    (0.0,    288.15, -6.5,   101325.0),
    (11.0,   216.65,  0.0,    22632.06),
    (20.0,   216.65,  1.0,     5474.889),
    (32.0,   228.65,  2.8,      868.0187),
    (47.0,   270.65,  0.0,      110.9063),
    (51.0,   270.65, -2.8,       66.93887),
    (71.0,   214.65, -2.0,        3.956420),
]
_R_GEO_KM = 6356.766   # radio terrestre para altitud geopotencial


def us_standard_atmosphere(h_km: float) -> Tuple[float, float, float]:
    """
    Devuelve (T [K], p [Pa], rho [kg/m^3]) a la altitud geométrica h_km según
    la US Standard Atmosphere 1976. Válido 0–86 km; por encima usa decaimiento
    exponencial suave (la termosfera no es relevante para q/calor del SpaceLiner).
    """
    if h_km <= 0.0:
        return _LAYERS[0][1], _LAYERS[0][3], _LAYERS[0][3] / (R_AIR * _LAYERS[0][1])

    # altitud geométrica -> geopotencial
    h_geo = _R_GEO_KM * h_km / (_R_GEO_KM + h_km)

    if h_geo > 84.852:
        # extensión exponencial por encima del modelo de capas (poco relevante)
        T = 186.87
        _, p86, _ = us_standard_atmosphere(84.852 * _R_GEO_KM / (_R_GEO_KM - 84.852))
        rho86 = p86 / (R_AIR * T)
        scale = 6.0
        rho = rho86 * math.exp(-(h_km - 86.0) / scale)
        p = rho * R_AIR * T
        return T, p, rho

    # localizar capa
    base_h, base_T, lapse, base_P = _LAYERS[0]
    for L in _LAYERS:
        if h_geo >= L[0]:
            base_h, base_T, lapse, base_P = L
        else:
            break

    dh = h_geo - base_h
    if abs(lapse) < 1e-9:
        T = base_T
        p = base_P * math.exp(-G0 * dh * 1000.0 / (R_AIR * base_T))
    else:
        T = base_T + lapse * dh
        p = base_P * (T / base_T) ** (-G0 / (lapse / 1000.0 * R_AIR))
    rho = p / (R_AIR * T)
    return T, p, rho

# -----------------------------------------------------------------------------
# Performance: precomputed atmosphere look-up table
# -----------------------------------------------------------------------------
# us_standard_atmosphere is invoked tens of millions of times per analysis (60+
# evaluations per altitude_for_density bisection × hundreds of trajectories).
# Recomputing the piece-wise exponential fit every time is prohibitively slow
# in pure Python. We precompute a dense table once and replace every later
# evaluation by a vectorisable np.interp lookup.
# Empirical error vs the analytic USSA-76: < 0.1 % across 0–120 km.
_USSA_H_KM = np.linspace(0.0, 120.0, 5001)            # 24-m spacing
_USSA_RHO = np.array([us_standard_atmosphere(h)[2] for h in _USSA_H_KM])
_USSA_T   = np.array([us_standard_atmosphere(h)[0] for h in _USSA_H_KM])
_USSA_P   = np.array([us_standard_atmosphere(h)[1] for h in _USSA_H_KM])
# Reverse-sorted density (rho decreases with altitude), used for the inverse
# lookup altitude_for_density(rho).
_USSA_RHO_REV = _USSA_RHO[::-1]
_USSA_H_REV   = _USSA_H_KM[::-1]


def density(h_km):
    """Densidad atmosférica USSA-76 [kg/m^3]. Look-up table interpolado."""
    return float(np.interp(h_km, _USSA_H_KM, _USSA_RHO))


def altitude_for_density(rho_target):
    """
    Altitud [km] correspondiente a una densidad dada (USSA-76). Es la inversa
    de density(): interpola sobre la tabla con rho decreciente. Para valores
    fuera del rango de la tabla devuelve los extremos (0 o 120 km), igual que
    haría la bisección original.
    """
    return float(np.interp(rho_target, _USSA_RHO_REV, _USSA_H_REV))


# ==============================================================================
# 2. CARGAS AEROTERMODINÁMICAS
# ==============================================================================
def dynamic_pressure_kpa(h_km: float, vel_mps: float) -> float:
    """q = 0.5*rho*V^2  [kPa]."""
    return 0.5 * density(h_km) * vel_mps * vel_mps / 1000.0


def heat_flux_mwm2(h_km: float, vel_mps: float, nose_radius_m: float = SL_NOSE_RADIUS_M) -> float:
    """
    Flujo de calor de remanso (Chapman), MISMA forma/constante que tu motor para
    preservar tu calibración: q = K_CHAPMAN * sqrt(rho) * (V/1e4)^3.05  [MW/m^2].
    """
    rho = density(h_km)
    k = K_CHAPMAN * ((SL_NOSE_RADIUS_M / nose_radius_m) ** 0.5)
    return k * math.sqrt(max(rho, 0.0)) * (vel_mps / 1.0e4) ** 3.05


# ==============================================================================
# 3. PLANEO EN EQUILIBRIO (perfil altitud-velocidad FÍSICO)
# ==============================================================================
def equilibrium_glide_altitude(
    vel_mps: float,
    wing_loading_pa: float,
    cl: float,
) -> float:
    """
    Altitud [km] del planeo en equilibrio para una velocidad dada.
        0.5*rho*V^2*CL = (W/S) * (1 - (V/V_c)^2)
    - wing_loading_pa = (m*g)/S  [Pa]  (carga alar)
    - cl              = coef. de sustentación de crucero hipersónico
    Devuelve la altitud que cumple el balance de sustentación.
    """
    v = max(vel_mps, 1.0)
    centrifugal_relief = max(0.05, 1.0 - (v / V_CIRCULAR_MPS) ** 2)
    rho_req = 2.0 * wing_loading_pa * centrifugal_relief / (v * v * cl)
    return altitude_for_density(rho_req)


def burnout_velocity_for_range(glide_range_km: float, l_over_d: float) -> float:
    """
    Velocidad inercial de apagado (MECO) necesaria para PLANEAR un alcance dado,
    invirtiendo la ecuación de alcance del equilibrium glide:

        R = (L/D)·(R_E/2)·ln[ 1 / (1 − (V/V_c)²) ]
        =>  V = V_c · sqrt( 1 − exp( −2R / ((L/D)·R_E) ) )

    Es la clave para que la energía/velocidad (y por tanto la altitud) NO sean
    constantes fijas: dependen del ALCANCE de cada ruta. Rutas cortas requieren
    menos V (menor apogeo); rutas largas se acercan a la velocidad orbital.
    """
    R = max(20.0, float(glide_range_km))
    x = 2.0 * R / max(0.1, l_over_d * R_EARTH_KM)
    val = min(max(1.0 - math.exp(-x), 0.0), 0.999)
    return V_CIRCULAR_MPS * math.sqrt(val)


def glide_altitude_lut(wing_loading_pa: float, cl: float,
                       v_min: float = 150.0, v_max: float = 8000.0, n: int = 140):
    """Tabla (V -> altitud de planeo en equilibrio) para interpolar rápido."""
    vg = [v_min + (v_max - v_min) * i / (n - 1) for i in range(n)]
    ag = [equilibrium_glide_altitude(v, wing_loading_pa, cl) for v in vg]
    return vg, ag


def glide_corridor(
    v_start: float = 7000.0,
    v_end: float = 800.0,
    wing_loading_pa: float = 2600.0,   # ~ m*g/S del SpaceLiner orbiter (calibrable)
    cl: float = 0.30,                  # CL de crucero hipersónico (calibrable, L/D≈3.5)
    n: int = 30,
):
    """Devuelve [(V, alt_km, q_kPa, heat_MWm2)] del corredor de planeo físico."""
    out = []
    for i in range(n):
        v = v_start + (v_end - v_start) * i / (n - 1)
        h = equilibrium_glide_altitude(v, wing_loading_pa, cl)
        out.append((v, h, dynamic_pressure_kpa(h, v), heat_flux_mwm2(h, v)))
    return out


# ==============================================================================
# 4. DEMOSTRACIÓN / VALIDACIÓN
# ==============================================================================
if __name__ == "__main__":
    print("=" * 74)
    print("KERNEL FÍSICO — atmósfera US Std 1976, q, flujo de calor y planeo")
    print("=" * 74)

    print("\n[1] Densidad: modelo exponencial actual vs. US Standard 1976")
    print(f"{'h (km)':>7}{'exp(-h/8.5)':>16}{'US Std 1976':>16}{'factor':>10}")
    for h in (20, 30, 40, 50, 60, 70, 80):
        rho_exp = 1.225 * math.exp(-h / 8.5)
        rho_std = density(h)
        print(f"{h:>7}{rho_exp:>16.3e}{rho_std:>16.3e}{rho_exp/rho_std:>9.1f}x")

    print("\n[2] Cargas en el estado de referencia DLR (MECO ~80 km, 7.4 km/s rel.)")
    for h, v in [(80, 7400), (70, 7000), (60, 6500), (50, 5000), (35, 2500)]:
        print(f"  h={h:>3} km, V={v:>5} m/s -> q={dynamic_pressure_kpa(h, v):6.1f} kPa | "
              f"heat={heat_flux_mwm2(h, v):4.2f} MW/m^2")

    print("\n[3] Corredor de planeo en equilibrio (perfil altitud-velocidad físico)")
    print(f"{'V (m/s)':>8}{'Mach':>6}{'alt (km)':>10}{'q (kPa)':>9}{'heat':>8}")
    ok = True
    for v, h, q, hf in glide_corridor():
        flag = "" if (q <= 40.0 and hf <= 2.5) else "  <-- excede límite"
        if flag:
            ok = False
        print(f"{v:>8.0f}{v/310.0:>6.1f}{h:>10.1f}{q:>9.1f}{hf:>8.2f}{flag}")
    print("\nLímites DLR: q<=40 kPa, nz<=2.5g, heat objetivo ~1-2 MW/m^2.")
    print("Corredor de planeo dentro de límites:" , "SÍ" if ok else "revisar calibración (W/S, CL)")


# ==============================================================================
# 5. FÍSICA DEL BOOM SÓNICO  (método simplificado de Carlson; calibrado al DLR)
# ==============================================================================
# Implementa las ecuaciones de Carlson (NASA TP-1122, 1978) que usa el DLR-SART,
# con las constantes CALIBRADAS para reproducir las curvas de referencia de
# Callsen, Wilken, Sippel, "Analysis of sonic boom propagation and population
# disturbance of hypersonic vehicle trajectories", CEAS Space J. 17, 797-814
# (2025), Figs 23-24:
#   * Dp(h):  ~10 Pa @ 50 km, ~37 @ 40, ~75 @ 30, pico 125-200 Pa.
#   * ancho lateral d_y,c: ~170 km/lado @ 70 km -> ~40 km/lado @ 20 km (se estrecha).
#
# Estas funciones son la ÚNICA fuente de verdad de la física del boom: las usan
# tanto el integrador EPD del motor (calculate_total_exposure) como el script de
# validación, de modo que validamos exactamente el mismo modelo que generamos.
SL_LENGTH_M        = 65.6      # longitud de la etapa de pasajeros SpaceLiner-7 [m]
SL_SHAPE_KS        = 0.20      # factor de forma de Whitham (estimación SpaceX/DLR)
CARLSON_KP_KR      = 1.9       # amplificación de presión x reflexión en suelo
CARLSON_K_CAL      = 0.00663   # calibración global a la curva Dp(h) del DLR
BOOM_K_DC          = 1.76      # factor de corte lateral de Carlson (calibrado al DLR)
BOOM_CUTOFF_MACH   = 1.3       # Mach por debajo del cual el boom no alcanza el suelo
SPEED_OF_SOUND_MPS = 310.0     # a representativa en la banda de planeo
ANSI_DP50_PA       = 130.0     # punto medio de la curva de molestia ANSI
ANSI_K             = 0.035     # pendiente de la curva de molestia ANSI
P_GROUND_PA        = 101325.0


def sonic_boom_overpressure(h_km: float, mach: float,
                            length_m: float = SL_LENGTH_M,
                            k_shape: float = SL_SHAPE_KS) -> float:
    """
    Sobrepresión de pico Dp_max [Pa] del boom en N (Carlson, Ec. 1):

        Dp = K_cal * Kp*Kr * sqrt(p_v * p_g) * (M^2-1)^(1/8) * h^(-3/4) * l^(3/4) * K_S

    p_v = presión atmosférica a la altitud del vehículo (US Std 1976); p_g = presión
    a nivel del suelo. La constante K_cal está calibrada para reproducir la curva
    Dp-vs-altitud del DLR. Devuelve 0 si M<=Mc o por encima del cutoff acústico.
    """
    if mach <= BOOM_CUTOFF_MACH or h_km <= 0.0:
        return 0.0
    p_v = us_standard_atmosphere(h_km)[1]
    return (CARLSON_K_CAL * CARLSON_KP_KR * math.sqrt(max(1e-6, p_v * P_GROUND_PA))
            * ((mach * mach - 1.0) ** 0.125) * (h_km ** -0.75)
            * (length_m ** 0.75) * k_shape)


def sonic_boom_halfwidth_km(h_km: float, mach: float,
                            k_dc: float = BOOM_K_DC,
                            mach_cutoff: float = BOOM_CUTOFF_MACH) -> float:
    """
    Semiancho lateral de la huella d_y,c [km] a UN lado (Carlson, Ec. 3):

        d_y,c = K_dc * (h/M) * sqrt( (M^2 - Mc^2) / (Mc^2 - 1) )

    Es el corte por refracción: el boom no llega al suelo más allá de esta
    distancia. SE ESTRECHA al disminuir la altitud (a diferencia de un ancho fijo).
    """
    if mach <= mach_cutoff or h_km <= 0.0:
        return 0.0
    return k_dc * (h_km / mach) * math.sqrt((mach * mach - mach_cutoff ** 2)
                                            / (mach_cutoff ** 2 - 1.0))


def sonic_boom_annoyance(dp_pa: float,
                         dp50: float = ANSI_DP50_PA, k: float = ANSI_K) -> float:
    """
    Fracción de población molestada para una sobrepresión dada, según la curva
    dosis-respuesta ANSI (la referencia primaria del DLR). Umbral crítico ~20 Pa:
    por debajo, <=5% molestados.
    """
    return 1.0 / (1.0 + math.exp(-k * (dp_pa - dp50)))
