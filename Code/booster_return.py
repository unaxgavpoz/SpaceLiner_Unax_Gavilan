"""
================================================================================
 SPACELINER — RETORNO DEL BOOSTER E "IN-AIR-CAPTURING" (Punto 2 — CÓDIGO APARTE)
================================================================================

Herramienta INDEPENDIENTE (no se importa desde la app) para modelar el regreso
de la PRIMERA ETAPA reutilizable del SpaceLiner tras la separación, y decidir su
PISTA DE ATERRIZAJE:
  - si el propio spaceport de despegue admite aterrizaje horizontal
    (Can_Land_Horizontal == YES) -> regreso al sitio de lanzamiento (RTLS) vía
    captura en vuelo;
  - si NO -> aeropuerto adecuado más cercano dentro de la huella de retorno del
    booster (de la base mundial de aeropuertos).

--------------------------------------------------------------------------------
BASE EN LA LITERATURA (DLR-SART)
--------------------------------------------------------------------------------
- "Tras la separación, la etapa vacía es CAPTURADA EN VUELO durante el descenso
  subsónico y REMOLCADA de vuelta por un avión, antes de soltarse para un
  aterrizaje planeado autónomo en pista" (in-air-capturing, IAC).
      · Sippel, Klevanski, "Simulation of Dynamic Control Environments of the
        In-Air-Capturing Mechanism", 6th Int. Symp. Launcher Technology, 2005.
      · Preliminary safety assessment of the DLR SpaceLiner vehicle, 2019.
- Booster: 9 motores LOX/LH2, empuje total ~21.600 kN.
      · Corriveau, "Pre-Design on the SpaceLiner7's Reusable Booster Stage",
        SART TN-015/2011.

MODELO (huella de retorno por estado energético, mismo "equilibrium glide" que
el módulo de aborto, con la fineza L/D del BOOSTER alado):
    R_max = (L/D) * (R_E/2) * ln[ 1 / (1 - (V_E/V_c)^2) ],  V_E=sqrt(V^2+2 g0 h)
La huella se centra en el PUNTO DE SEPARACIÓN (proyectado downrange desde el
lanzamiento a lo largo del azimut de ascenso). Un sitio es válido si cae dentro.

--------------------------------------------------------------------------------
LIMITACIÓN DE DATOS (airports.csv = base OpenFlights)
--------------------------------------------------------------------------------
airports.csv NO incluye longitud de pista. Como proxy de "pista apta para un
avión estándar" se usa la presencia de CÓDIGO IATA (aeropuertos comerciales).
Para filtrar por longitud real de pista, fusiona la tabla 'runways.csv' de
OurAirports (campo length_ft) por ICAO y ajusta MIN_RUNWAY_M abajo: el gancho
ya está preparado (parámetro runway_length_provider).
================================================================================
"""

from __future__ import annotations

import os
import csv
import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np
from pyproj import Geod

R_EARTH_KM = 6371.0
G0 = 9.80665
V_CIRCULAR_MPS = math.sqrt(G0 * R_EARTH_KM * 1000.0)
SPEED_OF_SOUND_MPS = 310.0
_GEOD = Geod(ellps="WGS84")


def _db_path(filename: str) -> str:
    base = os.path.dirname(os.path.abspath(__file__))
    p = os.path.abspath(os.path.join(base, "..", "Database", filename))
    if not os.path.exists(p):
        raise FileNotFoundError(f"No se encuentra '{filename}' en {p}")
    return p


# ==============================================================================
# 1. PARÁMETROS DEL BOOSTER Y ESTADO DE SEPARACIÓN
# ==============================================================================
@dataclass
class BoosterParams:
    """Fineza y tope de alcance del booster alado (calibrables)."""
    ld_hypersonic: float = 2.5      # etapa alada, romo en hipersónico
    ld_subsonic: float = 5.0        # planeo subsónico antes de captura
    crossrange_ratio: float = 0.30
    backrange_ratio: float = 0.15
    max_reach_cap_km: float = 4000.0

    def ld_at_mach(self, mach: float) -> float:
        if mach <= 1.0:
            return self.ld_subsonic
        if mach >= 5.0:
            return self.ld_hypersonic
        f = (mach - 1.0) / 4.0
        return self.ld_subsonic + f * (self.ld_hypersonic - self.ld_subsonic)


@dataclass
class SeparationState:
    """
    Estado en la separación del booster (BECO). Por defecto valores razonables;
    para una ruta concreta, tómalos del punto BECO de tu propio inject_kinematics
    (índice 'Beco_Idx' de la telemetría).
    """
    downrange_km: float = 80.0      # distancia recorrida desde el lanzamiento
    altitude_km: float = 60.0
    velocity_mps: float = 3500.0    # ~Mach 11 a la separación


def reach_km(alt_km: float, vel_mps: float, p: BoosterParams) -> float:
    v_e = math.sqrt(vel_mps * vel_mps + 2.0 * G0 * alt_km * 1000.0)
    ratio = min(v_e / V_CIRCULAR_MPS, 0.9995)
    ld = p.ld_at_mach(vel_mps / SPEED_OF_SOUND_MPS)
    r = ld * (R_EARTH_KM / 2.0) * math.log(1.0 / (1.0 - ratio * ratio))
    return float(min(max(r, 0.0), p.max_reach_cap_km))


# ==============================================================================
# 2. CARGA DE SITIOS (spaceports con pista + aeropuertos)
# ==============================================================================
@dataclass
class Runway:
    name: str
    lat: float
    lon: float
    country: str
    kind: str          # 'spaceport' | 'airport'
    code: str = ""


def load_landing_spaceports(csv_path: Optional[str] = None) -> List[Runway]:
    import pandas as pd
    df = pd.read_csv(csv_path or _db_path("spaceports_evaluated.csv"), sep=";")
    m = df["Can_Land_Horizontal"].astype(str).str.upper() == "YES"
    return [Runway(str(r["Name"]), float(r["Lat"]), float(r["Lon"]),
                   str(r.get("Region", "")), "spaceport")
            for _, r in df[m].iterrows()]


def load_airports(csv_path: Optional[str] = None,
                  require_iata: bool = True) -> List[Runway]:
    """
    Carga airports.csv (formato OpenFlights, SIN cabecera). Columnas (0-based):
    1=name, 3=country, 4=IATA, 5=ICAO, 6=lat, 7=lon. Por defecto solo aeropuertos
    con IATA (proxy de pista comercial apta para avión estándar).
    """
    path = csv_path or _db_path("airports.csv")
    out: List[Runway] = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) < 8:
                continue
            try:
                name, country = row[1], row[3]
                iata, icao = row[4].strip(), row[5].strip()
                lat, lon = float(row[6]), float(row[7])
            except (ValueError, IndexError):
                continue
            iata_valid = len(iata) == 3 and iata.isalpha()
            if require_iata and not iata_valid:
                continue
            out.append(Runway(name, lat, lon, country, "airport",
                              iata if iata_valid else icao))
    return out


# ==============================================================================
# 3. ANÁLISIS DE RETORNO DEL BOOSTER
# ==============================================================================
@dataclass
class BoosterReturnResult:
    launch_site: str
    separation_lat: float
    separation_lon: float
    footprint_km: float
    rtls_possible: bool                 # ¿regresa al propio spaceport?
    landing_site: Optional[Runway]      # best (closest) runway picked
    landing_distance_km: float
    landing_bearing_deg: float
    notes: str
    # NEW: every runway that falls inside the booster's return footprint, sorted
    # by distance from BECO (closest first). Allows the UI to show every
    # alternative landing site, not only the best one.
    reachable_runways: List[Tuple[Runway, float]] = field(default_factory=list)


def analyze_booster_return(
    launch_lat: float,
    launch_lon: float,
    launch_name: str,
    ascent_azimuth_deg: float,
    launch_can_land: bool,
    spaceport_runways: List[Runway],
    airports: List[Runway],
    sep: Optional[SeparationState] = None,
    booster: Optional[BoosterParams] = None,
) -> BoosterReturnResult:
    sep = sep or SeparationState()
    booster = booster or BoosterParams()

    # 1) punto de separación = downrange desde el lanzamiento, en el azimut de ascenso
    sep_lon, sep_lat, _ = _GEOD.fwd(launch_lon, launch_lat,
                                    ascent_azimuth_deg, sep.downrange_km * 1000.0)

    # 2) huella de retorno (alcance de planeo del booster desde el estado de sep.)
    fp = reach_km(sep.altitude_km, sep.velocity_mps, booster)

    # 3) Construir la lista COMPLETA de pistas viables dentro de la huella.
    #    Spaceports primero (si admiten aterrizaje horizontal) y luego aeropuertos.
    #    En el caso del spaceport de lanzamiento, solo entra si la base lo marca
    #    como apto para aterrizaje horizontal (launch_can_land=True).
    launch_runway = Runway(launch_name, launch_lat, launch_lon, "", "spaceport (launch)")
    candidates: List[Runway] = []
    if launch_can_land:
        candidates.append(launch_runway)
    candidates.extend(spaceport_runways)
    candidates.extend(airports)

    reachable: List[Tuple[Runway, float]] = []
    seen_coords = set()
    for rw in candidates:
        # evitar duplicar el spaceport de lanzamiento si también está en la lista de spaceports
        key = (round(rw.lat, 3), round(rw.lon, 3))
        if key in seen_coords:
            continue
        d = _GEOD.inv(sep_lon, sep_lat, rw.lon, rw.lat)[2] / 1000.0
        if d <= fp:
            reachable.append((rw, d))
            seen_coords.add(key)
    reachable.sort(key=lambda x: x[1])    # closest first

    # 4) Decisión de aterrizaje principal.
    #    RTLS si el propio spaceport admite aterrizaje horizontal y está en la huella.
    rtls = bool(launch_can_land and any(
        rw.name == launch_name and dist <= fp for rw, dist in reachable))

    if rtls:
        # el principal es el propio launch site
        d_launch = next(d for rw, d in reachable if rw.name == launch_name)
        return BoosterReturnResult(
            launch_name, sep_lat, sep_lon, fp, True,
            launch_runway, d_launch, (ascent_azimuth_deg + 180.0) % 360.0,
            "RTLS: regreso al spaceport de lanzamiento vía captura en vuelo (IAC).",
            reachable,
        )

    if not reachable:
        return BoosterReturnResult(
            launch_name, sep_lat, sep_lon, fp, False, None, float("inf"), 0.0,
            "Sin pista dentro de la huella de retorno: requiere remolque de mayor "
            "alcance o paracaídas/recuperación marítima.",
            [],
        )

    # principal = runway más cercano (ya ordenado)
    best, best_d = reachable[0]
    best_brg = _GEOD.inv(sep_lon, sep_lat, best.lon, best.lat)[0] % 360.0
    note = (f"Aterrizaje principal en {best.kind} '{best.name}' ({best.code}, {best.country}); "
            f"{len(reachable)} pistas viables dentro de la huella.")
    return BoosterReturnResult(launch_name, sep_lat, sep_lon, fp, False,
                               best, best_d, best_brg, note, reachable)


# ==============================================================================
# 5. DEMOSTRACIÓN
# ==============================================================================
# ==============================================================================
# 4. INTERFAZ PARA LA APP (uso desde desktop_spaceliner.py)
# ==============================================================================
def _launch_sites_df():
    """Tabla cruda de spaceports (incluyendo Min/Max azimuth y Can_*) para la app."""
    import pandas as pd
    return pd.read_csv(_db_path("spaceports_evaluated.csv"), sep=";")


def _ascent_azimuth(amin: float, amax: float) -> float:
    """Centro del corredor de ascenso permitido (maneja envoltura 0/360)."""
    width = (amax - amin) if amax >= amin else (360.0 - amin + amax)
    return (amin + width / 2.0) % 360.0


def analyze_all_launch_sites(
    sep: Optional[SeparationState] = None,
    booster: Optional[BoosterParams] = None,
    require_iata: bool = True,
):
    """
    Ejecuta `analyze_booster_return` para CADA spaceport con despegue vertical y
    devuelve la lista de resultados, los conjuntos de pistas considerados y el
    DataFrame fuente. Esta es la API que consume la pestaña Booster Return de la
    app.
    """
    df = _launch_sites_df()
    spaceport_runways = load_landing_spaceports()
    airports = load_airports(require_iata=require_iata)
    launch_df = df[df["Can_Takeoff_Vertical"].astype(str).str.upper() == "YES"]

    results = []
    for _, r in launch_df.iterrows():
        can_land = str(r["Can_Land_Horizontal"]).upper() == "YES"
        az = _ascent_azimuth(float(r["Min_Azimuth"]), float(r["Max_Azimuth"]))
        res = analyze_booster_return(
            float(r["Lat"]), float(r["Lon"]), str(r["Name"]), az, can_land,
            spaceport_runways, airports, sep, booster,
        )
        # añade contexto del lanzamiento (para el plot/UI)
        results.append({
            "launch_name": res.launch_site,
            "launch_lat": float(r["Lat"]),
            "launch_lon": float(r["Lon"]),
            "ascent_azimuth_deg": az,
            "separation_lat": res.separation_lat,
            "separation_lon": res.separation_lon,
            "footprint_km": res.footprint_km,
            "rtls": res.rtls_possible,
            "landing_name": (res.landing_site.name if res.landing_site else None),
            "landing_lat": (res.landing_site.lat if res.landing_site else None),
            "landing_lon": (res.landing_site.lon if res.landing_site else None),
            "landing_kind": (res.landing_site.kind if res.landing_site else None),
            "landing_code": (res.landing_site.code if res.landing_site else ""),
            "landing_country": (res.landing_site.country if res.landing_site else ""),
            "landing_distance_km": res.landing_distance_km,
            "landing_bearing_deg": res.landing_bearing_deg,
            "notes": res.notes,
            # NEW: every runway inside the footprint (closest first) so the UI
            # can show all viable alternatives, not only the best one.
            "reachable_runways": [
                {"name": rw.name, "lat": rw.lat, "lon": rw.lon,
                 "kind": rw.kind, "code": rw.code, "country": rw.country,
                 "distance_km": dist}
                for rw, dist in res.reachable_runways
            ],
        })
    return {
        "results": results,
        "spaceport_runways": spaceport_runways,
        "airports": airports,
        "launch_df": launch_df,
    }


if __name__ == "__main__":
    import pandas as pd

    print("=" * 72)
    print("RETORNO DEL BOOSTER DEL SPACELINER — análisis de pista de aterrizaje")
    print("=" * 72)

    df = pd.read_csv(_db_path("spaceports_evaluated.csv"), sep=";")
    sp_runways = load_landing_spaceports()
    airports = load_airports(require_iata=True)
    print(f"Spaceports con pista: {len(sp_runways)} | aeropuertos (IATA): {len(airports)}")

    # spaceports con despegue vertical = puntos de lanzamiento del booster
    launch_df = df[df["Can_Takeoff_Vertical"].astype(str).str.upper() == "YES"]
    print(f"Spaceports con despegue vertical: {len(launch_df)}\n")

    print(f"{'Lanzamiento':<28}{'Can_land':<9}{'Huella':>8}{'  Aterrizaje recomendado'}")
    print("-" * 90)
    for _, r in launch_df.head(15).iterrows():
        can_land = str(r["Can_Land_Horizontal"]).upper() == "YES"
        # azimut de ascenso = centro del corredor seguro del spaceport
        amin, amax = float(r["Min_Azimuth"]), float(r["Max_Azimuth"])
        az = ((amin + (amax - amin if amax >= amin else (360 - amin + amax)) / 2.0) % 360.0)
        res = analyze_booster_return(
            float(r["Lat"]), float(r["Lon"]), str(r["Name"]), az, can_land,
            sp_runways, airports,
        )
        if res.landing_site is None:
            land = "— (sin pista en huella)"
        elif res.rtls_possible:
            land = "RTLS (mismo spaceport)"
        else:
            land = f"{res.landing_site.name[:32]} ({res.landing_distance_km:.0f} km)"
        print(f"{str(r['Name'])[:27]:<28}{'YES' if can_land else 'no':<9}"
              f"{res.footprint_km:>7.0f} {land}")

    print("\nNota: airports.csv (OpenFlights) no trae longitud de pista; se usa el")
    print("código IATA como proxy. Para filtrar por pista real, fusiona runways.csv")
    print("de OurAirports (length_ft) y ajusta el filtro de carga de aeropuertos.")
