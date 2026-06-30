# -*- coding: utf-8 -*-
"""
================================================================================
 EPD MODEL VALIDATION AGAINST DLR  (SpaceLiner Mission Designer)
================================================================================
Validates the project's sonic-boom / population-disturbance (EPD) model against
the DLR-SART reference, running OUR OWN engine on the DLR's published routes.

IMPORTANT - SAME MODEL AS THE GENERATOR
--------------------------------------------------------------------------------
This script does NOT re-implement the EPD. It calls the very same code used to
generate routes:
  * the boom physics lives in  flight_physics.sonic_boom_overpressure /
    _halfwidth_km / _annoyance   (Carlson method, calibrated to the DLR);
  * the EPD integral is  route_generator_spaceliner.PopulationIntegrator
    .calculate_total_exposure   (descent-only, 5-step lateral decay, two metrics).
So whatever is validated here is exactly what the optimiser uses.

The model follows Callsen, Wilken, Sippel, "Analysis of sonic boom propagation
and population disturbance of hypersonic vehicle trajectories", CEAS Space J. 17,
797-814 (2025) and Callsen et al., Acta Astronautica 212 (2023):
  * Carlson overpressure  Dp(h,M)              (Eq.1), calibrated to Fig. 23.
  * Carlson lateral cut-off d_y,c(h,M)         (Eq.3), calibrated to Fig. 24.
  * lateral overpressure decay in 5 steps      (Sect. 3.3).
  * ANSI annoyance dose-response               (Sect. 3.2).
  * two metrics: OVERFLOWN (millions) and ANNOYED/ANSI (thousands).

VALIDATION THAT MAKES SENSE
--------------------------------------------------------------------------------
Dp(h) and the lateral extent d_y,c(h) depend ONLY on the descent kinematic
profile, not on the ground track, so they are GEOMETRY-INDEPENDENT and are
validated directly against the DLR reference curves (the rigorous check of the
boom physics). The population numbers then follow; the overflown is checked
against the DLR anchor route Australia->Virginia (2 M overflown, 194 k annoyed).

PROJECT LAYOUT (paths relative to this file):
  Code/      this script + route_generator_spaceliner.py + flight_physics.py
  Database/  DLR_routes.xlsx  +  GHS_POP_*_4326_30ss_*.tif
  Images/    all outputs are written here

RUN:  python Code/epd_validation.py
================================================================================
"""
from pathlib import Path
import sys, glob, math, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from scipy.signal import savgol_filter
from pyproj import Geod
import rasterio
from rasterio.enums import Resampling

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DB   = ROOT / "Database"
IMG  = ROOT / "Images"
IMG.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))
import route_generator_spaceliner as rg          # the real engine
import flight_physics as fp                       # the real boom physics

GEOD = Geod(ellps="WGS84")
XLS  = DB / "DLR_routes.xlsx"
_tif = glob.glob(str(DB / "GHS_POP*4326_30ss*.tif")) or glob.glob(str(DB / "*.tif"))
if not _tif:
    raise FileNotFoundError(f"GHS-POP .tif not found in {DB}")
TIF = _tif[0]
SOS = fp.SPEED_OF_SOUND_MPS

# DLR reference (Callsen et al. 2025, Figs 23/24; anchor route)
DLR_DP_VS_ALT  = [(70, 7), (60, 9), (50, 10), (40, 37), (30, 75), (25, 160)]    # (km, Pa)
DLR_WID_VS_ALT = [(70, 170), (60, 150), (50, 90), (40, 70), (30, 55), (20, 42)]  # km/side
DLR_ANCHOR = {"Australia->Virginia": dict(overflown=2.0, annoyed=0.194)}         # millions

print(f"[data] {Path(TIF).name}")
PHYS = rg.PhysicsEngine(mission_class=1)
POP  = rg.PopulationIntegrator(TIF, downsample_deg=0.05)        # the engine's own integrator
if not getattr(POP, "raster_available", False):
    raise RuntimeError(f"PopulationIntegrator could not open {TIF}. Check the .tif path / file.")
print(f"[pop ] raster_available={POP.raster_available}, mem={'ok' if POP.mem is not None else 'disk'}")

# --- POPULATION SELF-TEST -------------------------------------------------- #
# The most common cause of "all-zero EPD" is a bad population raster/cache:
#   * a stale .ds50.npy cache next to the .tif (delete it to force a rebuild),
#   * a wrong .tif (not the GHS-POP EPSG:4326 30-arcsec product),
#   * a projected raster (e.g. Mollweide) sampled by lat/lon.
# We sample a few dense cities; if all read ~0 the EPD WILL be 0, so we stop
# with an actionable message instead of silently writing a table full of zeros.
_TEST = {"Tokyo": (35.68, 139.69), "Delhi": (28.6, 77.2),
         "New York": (40.7, -74.0), "Shanghai": (31.2, 121.5)}
_dens = {c: POP.get_density(la, lo) for c, (la, lo) in _TEST.items()}
print("[pop ] density self-test [persons/km^2]: "
      + ", ".join(f"{c}={v:.0f}" for c, v in _dens.items()))
if max(_dens.values()) < 1.0:
    raise RuntimeError(
        "Population density reads ~0 at major cities -> EPD would be all-zero.\n"
        f"  Likely a stale/corrupt cache. DELETE these files and re-run:\n"
        f"    {TIF}.ds50.npy\n    {TIF}.ds50.npy.meta.npy\n"
        "  Also verify the .tif is the GHS-POP R2023A 4326 30ss product (lat/lon, persons).")

# population raster for the MAPS only (display); the EPD itself uses POP/the engine
with rasterio.open(TIF) as src:
    _f = max(1, int(round(0.05 / abs(src.transform.a))))
    _oh, _ow = src.height // _f, src.width // _f
    POPA = src.read(1, out_shape=(_oh, _ow), resampling=Resampling.average).astype(float)
    _b = src.bounds
POPA = np.where((POPA < 0) | np.isnan(POPA), 0.0, POPA)
EXT = [_b.left, _b.right, _b.bottom, _b.top]

# --------------------------------------------------------------------------- #
R_KM = 6371.0

def _unwrap_lon(lon, ref):
    """Make longitudes continuous around a reference (handles the antimeridian)."""
    return ((np.asarray(lon) - ref + 180.0) % 360.0) - 180.0 + ref

def _wrap180(lon):
    return ((np.asarray(lon) + 180.0) % 360.0) - 180.0

def _gc_project(o, d, lat, lonu):
    """Along-track / cross-track distance [km] of each point on the o->d great circle."""
    az_od = GEOD.inv(o[1], o[0], d[1], d[0])[0]
    az_op, _, dop = GEOD.inv(np.full(len(lat), o[1]), np.full(len(lat), o[0]), lonu, lat)
    dop = dop / 1000.0
    dang = np.radians(az_op - az_od)
    dxt = np.arcsin(np.clip(np.sin(dop / R_KM) * np.sin(dang), -1, 1)) * R_KM
    dat = np.arccos(np.clip(np.cos(dop / R_KM) / np.cos(np.clip(dxt / R_KM, -1.5, 1.5)), -1, 1)) * R_KM
    behind = np.abs(((az_op - az_od + 180.0) % 360.0) - 180.0) > 90.0
    return np.where(behind, -dat, dat), dxt

def centerline(lat, lon, origin, dest, mode="gc", corridor=0.45, n=120, smooth=11):
    """Robust single-arc centreline from a digitised point cloud.
       Unwraps the antimeridian, orders points by along-track progress on the
       origin->destination great circle, filters the corridor, and selects one
       clean arc (south/north/gc/median). Returns wrapped [-180,180] lons or None."""
    du = _unwrap_lon(np.array([dest[1]]), origin[1])[0]
    lonu = _unwrap_lon(lon, origin[1])
    dat, dxt = _gc_project(origin, (dest[0], du), lat, lonu)
    L = GEOD.inv(origin[1], origin[0], dest[1], dest[0])[2] / 1000.0
    keep = (dat > -0.05 * L) & (dat < 1.05 * L) & (np.abs(dxt) < corridor * L)
    lat, lonu, dat, dxt = lat[keep], lonu[keep], dat[keep], dxt[keep]
    if len(lat) < 10:
        return None
    o = np.argsort(dat); lat, lonu, dat, dxt = lat[o], lonu[o], dat[o], dxt[o]
    edges = np.linspace(dat.min(), dat.max(), n + 1); cl = []
    for i in range(n):
        b = (dat >= edges[i]) & (dat < edges[i + 1])
        if not b.any():
            continue
        if mode == "south":   k = np.argmin(lat[b])
        elif mode == "north": k = np.argmax(lat[b])
        elif mode == "gc":    k = np.argmin(np.abs(dxt[b]))
        else:                 k = np.argmin(np.abs(dxt[b] - np.median(dxt[b])))
        cl.append((lat[b][k], lonu[b][k]))
    cl = np.array(cl)
    if len(cl) > smooth:
        cl[:, 0] = savgol_filter(cl[:, 0], smooth, 2); cl[:, 1] = savgol_filter(cl[:, 1], smooth, 2)
    cl[:, 1] = _wrap180(cl[:, 1])
    return cl

def split_segments(lon):
    """Index groups of a polyline split at antimeridian jumps (for clean plotting)."""
    lon = np.asarray(lon)
    if len(lon) < 2:
        return [np.arange(len(lon))]
    jumps = np.where(np.abs(np.diff(lon)) > 180.0)[0]
    return np.split(np.arange(len(lon)), jumps + 1)

def descent_profile(df):
    """Per descent point: lat, lon, dp_max, downrange, altitude (for the plots/maps)."""
    d = df["Distance_km"].to_numpy(); meco = float(df["Meco_Dist_km"].iloc[0])
    a = df["Alt_km"].to_numpy(); v = df["Vel_mps"].to_numpy()
    la = df["Lat"].to_numpy(); lo = df["Lon"].to_numpy()
    des = d > meco
    h = a[des]; M = v[des] / SOS
    dp = np.array([fp.sonic_boom_overpressure(hh, mm) for hh, mm in zip(h, M)])
    return dict(lat=la[des], lon=lo[des], dp=dp, dist=d[des], alt=h, mach=M)

# --------------------------------------------------------------------------- #
cfg = pd.read_excel(XLS, sheet_name="config")
res = {}
print("\n[run] evaluating routes with the ENGINE model ...")
for _, row in cfg.iterrows():
    name = str(row["name"])
    coords = pd.read_excel(XLS, sheet_name=str(row["coords_sheet"]))
    lat, lon = coords["lat"].to_numpy(float), coords["lon"].to_numpy(float)
    origin = (float(row["origin_lat"]), float(row["origin_lon"]))
    dest = (float(row["dest_lat"]), float(row["dest_lon"]))
    cl = centerline(lat, lon, origin, dest, str(row["mode"]))
    if cl is None or len(cl) < 10:
        print(f"   {name:22s} SKIPPED  (digitised track cannot be cleanly mapped)")
        continue
    # The centreline already runs from origin to destination spaceport (the
    # coords sheets in DLR_routes.xlsx are clean geodesic baselines built from
    # the published origin/destination of each anchor route). No further
    # extension is needed.
    track_lat, track_lon = cl[:, 0], cl[:, 1]
    df = PHYS.inject_kinematics(list(track_lat), list(track_lon))

    epd, epd_arr, carpet_arr = POP.calculate_total_exposure(df)     # <-- the engine's EPD
    prof = descent_profile(df)
    # attach per-descent-point annoyed (from the engine arrays) for the heat maps
    d = df["Distance_km"].to_numpy(); meco = float(df["Meco_Dist_km"].iloc[0])
    des = d > meco
    prof["ann"] = epd_arr[des]; prof["over"] = carpet_arr[des]
    heat = float(np.max([fp.heat_flux_mwm2(float(h), float(v))
                         for h, v in zip(df["Alt_km"], df["Vel_mps"])]))
    dheat = row["dlr_heat"]
    res[name] = dict(annoyed=epd / 1e6, overflown=carpet_arr.sum() / 1e6,
                     peak_dp=float(prof["dp"].max()) if prof["dp"].size else 0.0,
                     heat=heat, dlr_heat=float(dheat) if pd.notna(dheat) and dheat != "" else None,
                     prof=prof, zoom=(row.get("zoom_x0"), row.get("zoom_x1"),
                                      row.get("zoom_y0"), row.get("zoom_y1"), row.get("zoom_label")))
    a = DLR_ANCHOR.get(name)
    extra = f"  [DLR {a['overflown']:.1f}M/{a['annoyed']*1e3:.0f}k]" if a else ""
    print(f"   {name:22s} overflown={res[name]['overflown']:5.2f}M  "
          f"annoyed={res[name]['annoyed']*1e3:6.0f}k  peak dp={res[name]['peak_dp']:4.0f}Pa  "
          f"heat={heat:.2f}{extra}")
    if res[name]["overflown"] == 0.0:
        ndesc = int(des.sum()); nboom = int(prof["dp"].size)
        why = ("no descent segments (MECO beyond track)" if ndesc == 0 else
               "descent stays subsonic/above cutoff (no boom on ground)" if nboom == 0 else
               "boom carpet falls over unpopulated areas (ocean/desert)")
        print(f"       -> overflown=0 because: {why}  "
              f"[descent pts={ndesc}, boom pts={nboom}, meco={meco:.0f}/{d.max():.0f} km]")

names = list(res.keys())

# =========================================================================== #
#  OUTPUT 1 : overpressure & lateral-extent validation (geometry independent) #
# =========================================================================== #
ref = res.get("Australia->Virginia", res[names[0]])["prof"]
order = np.argsort(ref["alt"])
H = ref["alt"][order]; M = ref["mach"][order]
our_dp = np.array([fp.sonic_boom_overpressure(h, m) for h, m in zip(H, M)])
our_w  = np.array([fp.sonic_boom_halfwidth_km(h, m) for h, m in zip(H, M)])
fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
ax[0].plot(our_dp, H, "-", color="#1F4E78", lw=2.4, label="our model (engine)")
ax[0].plot([p for _, p in DLR_DP_VS_ALT], [a for a, _ in DLR_DP_VS_ALT], "s--",
           color="#c0392b", lw=1.8, ms=7, label="DLR (Callsen 2025)")
ax[0].set_xlabel("overpressure $\\Delta p$ [Pa]"); ax[0].set_ylabel("altitude [km]")
ax[0].set_title("Boom overpressure vs altitude", fontweight="bold")
ax[0].grid(alpha=0.3); ax[0].legend(); ax[0].set_xlim(0, 220); ax[0].set_ylim(20, 75)
ax[1].plot(our_w, H, "-", color="#1F4E78", lw=2.4, label="our model (engine)")
ax[1].plot([w for _, w in DLR_WID_VS_ALT], [a for a, _ in DLR_WID_VS_ALT], "s--",
           color="#c0392b", lw=1.8, ms=7, label="DLR (Callsen 2025)")
ax[1].set_xlabel("lateral half-width $d_{y,c}$ [km/side]"); ax[1].set_ylabel("altitude [km]")
ax[1].set_title("Boom lateral extent vs altitude (Carlson cut-off)", fontweight="bold")
ax[1].grid(alpha=0.3); ax[1].legend(); ax[1].set_ylim(20, 75)
fig.suptitle("EPD validation: sonic-boom physics vs DLR reference (geometry-independent)",
             fontweight="bold", fontsize=13)
plt.tight_layout(rect=[0, 0, 1, 0.96]); plt.savefig(IMG / "epd_overpressure_validation.png", dpi=140); plt.close()

# =========================================================================== #
#  OUTPUT 2 : overpressure vs downrange distance  (several routes, Fig.22)     #
# =========================================================================== #
fig, ax = plt.subplots(figsize=(11, 6))
for n in [x for x in names if res[x]["prof"]["dp"].size > 3][:6]:
    p = res[n]["prof"]
    ax.plot(p["dist"], p["dp"], lw=2, label=n.replace("->", u"\u2192"))
ax.axhline(20, color="grey", ls=":", lw=1.5)
ax.text(ax.get_xlim()[0] + 0.02 * (ax.get_xlim()[1]-ax.get_xlim()[0]), 22,
        "20 Pa annoyance threshold", color="grey", fontsize=8)
ax.set_xlabel("downrange distance [km]"); ax.set_ylabel("overpressure $\\Delta p$ [Pa]")
ax.set_title("Sonic-boom overpressure along the descent (several DLR routes)", fontweight="bold")
ax.grid(alpha=0.3); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(IMG / "epd_overpressure_vs_distance.png", dpi=130); plt.close()

# =========================================================================== #
#  OUTPUT 3 : per-route results table  (PNG + LaTeX)                           #
# =========================================================================== #
cols = ["Route", "Overflown [1e6]", "Annoyed [1e3]", "Peak dp [Pa]", "DLR over/ann", "heat our/DLR"]
def rowc(n):
    r = res[n]; a = DLR_ANCHOR.get(n)
    dlr = (f'{a["overflown"]:.1f}M / {a["annoyed"]*1e3:.0f}k' if a else "-")
    heat = f'{r["heat"]:.2f}' + (f'/{r["dlr_heat"]:.2f}' if r["dlr_heat"] else '')
    return [n.replace("->", u"\u2192"), f'{r["overflown"]:.2f}', f'{r["annoyed"]*1e3:.0f}',
            f'{r["peak_dp"]:.0f}', dlr, heat]
data = [rowc(n) for n in names]
fig, ax = plt.subplots(figsize=(12.5, 0.5 * len(data) + 1.5)); ax.axis("off")
t = ax.table(cellText=data, colLabels=cols, cellLoc="center", loc="center")
t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1, 1.7)
for j in range(len(cols)):
    c = t[0, j]; c.set_facecolor("#1F4E78"); c.set_text_props(color="white", fontweight="bold")
ax.set_title("EPD per-route results (engine model): overflown vs annoyed (ANSI)\n"
             "DLR: most routes < 100 k annoyed; anchor Australia->Virginia 2 M / 194 k.",
             fontweight="bold", fontsize=11, pad=12)
plt.tight_layout(); plt.savefig(IMG / "epd_results_table.png", dpi=150, bbox_inches="tight"); plt.close()

with open(IMG / "epd_results_table.tex", "w") as f:
    f.write("% Auto-generated by epd_validation.py\n\\begin{table}[t]\\centering\n")
    f.write("\\caption{EPD per-route results computed with the route-generation engine "
            "(Carlson boom + ANSI). Overflown in millions, annoyed (ANSI) in thousands. "
            "DLR anchor (Callsen et al.\\ 2025): Australia$\\rightarrow$Virginia 2\\,M / 194\\,k.}"
            "\\label{tab:epd}\\small\n\\begin{tabular}{lccccc}\\toprule\n")
    f.write("Route & Overflown [$10^6$] & Annoyed [$10^3$] & Peak $\\Delta p$ [Pa] & DLR over/ann & "
            "$\\dot q$ our/DLR \\\\\\midrule\n")
    for n in names:
        r = res[n]; a = DLR_ANCHOR.get(n); nm = n.replace("->", "$\\rightarrow$")
        dlr = (f'{a["overflown"]:.1f}M/{a["annoyed"]*1e3:.0f}k' if a else "--")
        heat = f'{r["heat"]:.2f}' + (f'/{r["dlr_heat"]:.2f}' if r["dlr_heat"] else '/--')
        f.write(f'{nm} & {r["overflown"]:.2f} & {r["annoyed"]*1e3:.0f} & {r["peak_dp"]:.0f} & {dlr} & {heat} \\\\\n')
    f.write("\\bottomrule\\end{tabular}\\end{table}\n")

# =========================================================================== #
def crop(a, e, x0, x1, y0, y1):
    left, right, bottom, top = e; Hh, Ww = a.shape
    px = (right - left) / Ww; py = (top - bottom) / Hh
    c0 = max(0, int((x0 - left) / px)); c1 = min(Ww, int((x1 - left) / px) + 1)
    r0 = max(0, int((top - y1) / py)); r1 = min(Hh, int((top - y0) / py) + 1)
    return a[r0:r1, c0:c1], [left + c0 * px, left + c1 * px, top - r1 * py, top - r0 * py]

zoom_routes = [n for n in names if pd.notna(res[n]["zoom"][0])][:3]

# =========================================================================== #
#  OUTPUT 4 : overpressure carpet maps per route  (Fig.13 style)              #
# =========================================================================== #
if zoom_routes:
    fig, axs = plt.subplots(1, len(zoom_routes), figsize=(6 * len(zoom_routes), 5.2)); axs = np.atleast_1d(axs)
    for k, n in enumerate(zoom_routes):
        p = res[n]["prof"]; ax = axs[k]
        zx0, zx1, zy0, zy1, zlab = [float(x) if i < 4 else x for i, x in enumerate(res[n]["zoom"])]
        sub, se = crop(POPA, EXT, zx0 - 5, zx1 + 5, zy0 - 5, zy1 + 5)
        ax.imshow(np.log10(sub + 1), extent=se, origin="upper", cmap="Greys", aspect="auto",
                  vmax=np.log10(2e4), alpha=0.5)
        if p["lon"].size > 1:
            pts = np.column_stack([p["lon"], p["lat"]]).reshape(-1, 1, 2)
            segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
            dpc = p["dp"][:-1]
            ok = np.abs(p["lon"][1:] - p["lon"][:-1]) < 180.0   # drop antimeridian jumps
            segs, dpc = segs[ok], dpc[ok]
            if len(segs):
                lc = LineCollection(segs, cmap="turbo", norm=plt.Normalize(0, 120))
                lc.set_array(dpc); lc.set_linewidth(3); ax.add_collection(lc)
        ax.set_xlim(zx0 - 5, zx1 + 5); ax.set_ylim(zy0 - 5, zy1 + 5)
        ax.set_title(f'{n.replace("->", chr(0x2192))}\nboom overpressure', fontsize=10, fontweight="bold")
        sm = plt.cm.ScalarMappable(cmap="turbo", norm=plt.Normalize(0, 120))
        plt.colorbar(sm, ax=ax, fraction=0.045, label="$\\Delta p$ [Pa]")
    fig.suptitle("Sonic-boom overpressure carpet along the descent (per route)", fontweight="bold", fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.95]); plt.savefig(IMG / "epd_overpressure_carpets.png", dpi=130); plt.close()

# =========================================================================== #
#  OUTPUT 5 : population disturbance heat-maps per route  (Fig.14 style)       #
# =========================================================================== #
if zoom_routes:
    fig, axs = plt.subplots(1, len(zoom_routes), figsize=(6 * len(zoom_routes), 5.2)); axs = np.atleast_1d(axs)
    for k, n in enumerate(zoom_routes):
        p = res[n]["prof"]; ax = axs[k]
        zx0, zx1, zy0, zy1, zlab = [float(x) if i < 4 else x for i, x in enumerate(res[n]["zoom"])]
        sub, se = crop(POPA, EXT, zx0, zx1, zy0, zy1)
        im = ax.imshow(sub, extent=se, origin="upper", cmap="inferno", aspect="auto", vmin=0, vmax=8000)
        if p["lon"].size > 1 and p["ann"].max() > 0:
            ax.scatter(p["lon"], p["lat"], s=6 + 60 * p["ann"] / p["ann"].max(),
                       c="#39ff14", alpha=0.7, edgecolors="none")
        ax.set_xlim(zx0, zx1); ax.set_ylim(zy0, zy1)
        ax.set_title(f'{n.replace("->", chr(0x2192))}\n{zlab}', fontsize=10, fontweight="bold")
        plt.colorbar(im, ax=ax, fraction=0.045, label="pop / km$^2$")
    fig.suptitle("Population disturbance: GHS-POP density + annoyed people along the descent (per route)",
                 fontweight="bold", fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.95]); plt.savefig(IMG / "epd_disturbance_heatmaps.png", dpi=130); plt.close()

# =========================================================================== #
#  OUTPUT 6 : route regeneration after mapping                                #
# =========================================================================== #
logp = np.log10(POPA[::2, ::2] + 1.0)
ncol = 3; nrow = int(np.ceil(len(names) / ncol))
fig, axs = plt.subplots(nrow, ncol, figsize=(6.3 * ncol, 3.4 * nrow)); axs = np.atleast_1d(axs).ravel()
for i, n in enumerate(names):
    p = res[n]["prof"]; ax = axs[i]
    ax.imshow(logp, extent=EXT, origin="upper", cmap="Greys", aspect="auto", vmax=np.log10(2e4), alpha=0.6)
    if p["lon"].size > 1:
        for sg in split_segments(p["lon"]):
            if len(sg) > 1:
                ax.plot(p["lon"][sg], p["lat"][sg], color="#e8141b", lw=2.2)
        ax.plot([], [], color="#e8141b", lw=2.2, label="descent (EPD)")
        _lo = _wrap180(p["lon"])
        ax.set_xlim(_lo.min() - 10, _lo.max() + 10); ax.set_ylim(p["lat"].min() - 10, p["lat"].max() + 10)
    ax.set_title(n.replace("->", u"\u2192"), fontweight="bold", fontsize=10); ax.legend(loc="lower left", fontsize=7)
for j in range(len(names), len(axs)):
    axs[j].axis("off")
fig.suptitle("DLR routes after mapping - descent segments that generate the boom (EPD-counted)",
             fontweight="bold", fontsize=13)
plt.tight_layout(rect=[0, 0, 1, 0.97]); plt.savefig(IMG / "route_generation_after_mapping.png", dpi=120); plt.close()

# =========================================================================== #
#  OUTPUT 7 : lateral Delta p distribution at altitudes 70/60/50/40/30/20 km  #
#             (Callsen et al. 2025, Fig. 24 style)                             #
# =========================================================================== #
# For each reference altitude h_ref we find, on each route, the descent point
# closest to h_ref and evaluate the off-track decay Dp(y) = Dp_max(1 - y/dyc)^2
# of the Carlson lateral cut-off (Eq. carlson-width). The Mach number labelled
# next to each curve is the one used at that altitude.
H_REF = [70, 60, 50, 40, 30, 20]
fig, axs = plt.subplots(2, 3, figsize=(15, 9.2)); axs = axs.ravel()
for k, h_ref in enumerate(H_REF):
    ax = axs[k]
    for nm in names:
        p = res[nm]["prof"]
        if p["alt"].size == 0: continue
        # closest descent point to this altitude (and within +/- 5 km tolerance)
        i = int(np.argmin(np.abs(p["alt"] - h_ref)))
        if abs(p["alt"][i] - h_ref) > 5.0: continue
        h, M = float(p["alt"][i]), float(p["mach"][i])
        if M <= 1.3: continue
        dp_max = fp.sonic_boom_overpressure(h, M)
        dyc = fp.sonic_boom_halfwidth_km(h, M)
        if not np.isfinite(dyc) or dyc <= 0: continue
        y = np.linspace(-dyc, dyc, 81)
        dp = dp_max * (1.0 - np.abs(y) / dyc) ** 2
        ax.plot(y, dp, lw=2.0,
                label=f"{nm.replace('->', chr(0x2192))} (Mach {M:.1f})")
    ax.set_title(f"{h_ref} km", fontsize=12, fontweight="bold")
    ax.set_xlabel("lateral distance [km]"); ax.set_ylabel("overpressure $\\Delta p$ [Pa]")
    ax.set_xlim(-200, 200); ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="upper right")
fig.suptitle("Lateral overpressure distribution at descent altitudes (per route)\n"
             "Callsen et al. (2025) Fig. 24 style", fontweight="bold", fontsize=13)
plt.tight_layout(rect=[0, 0, 1, 0.95]); plt.savefig(IMG / "epd_lateral_overpressure.png", dpi=130); plt.close()

# =========================================================================== #
#  OUTPUT 8 : per-route world maps of disturbed population                     #
#             (Callsen et al. 2025, Fig. 14 style)                             #
# =========================================================================== #
# For each route: a full-world map (Mercator-ish) with GHS-POP density in light
# grey and the descent ground track coloured by annoyed-people-per-cell.
WORLD_LOG = np.log10(POPA[::2, ::2] + 1.0)
for nm in names:
    p = res[nm]["prof"]
    if p["lon"].size < 2: continue
    fig, ax = plt.subplots(figsize=(13, 6.0))
    ax.imshow(WORLD_LOG, extent=EXT, origin="upper", cmap="Greys",
              aspect="auto", vmax=np.log10(2e4), alpha=0.55)
    # the descent track, coloured by annoyed/cell (split at antimeridian)
    ann = p["ann"]; lo, la = p["lon"], p["lat"]
    vmax = max(1.0, float(np.percentile(ann[ann > 0], 95)) if (ann > 0).any() else 1.0)
    for sg in split_segments(lo):
        if len(sg) < 2: continue
        pts = np.column_stack([lo[sg], la[sg]]).reshape(-1, 1, 2)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(segs, cmap="RdYlGn_r", norm=plt.Normalize(0, vmax))
        lc.set_array(ann[sg][:-1]); lc.set_linewidth(3.2); ax.add_collection(lc)
    ax.set_xlim(-180, 180); ax.set_ylim(-60, 80)
    ax.set_xlabel("Longitude [deg]"); ax.set_ylabel("Latitude [deg]")
    ax.set_title(f"Boom-disturbed population along the descent: "
                 f"{nm.replace('->', chr(0x2192))}", fontweight="bold")
    sm = plt.cm.ScalarMappable(cmap="RdYlGn_r", norm=plt.Normalize(0, vmax))
    plt.colorbar(sm, ax=ax, fraction=0.025, pad=0.02, label="annoyed people per cell")
    safe = nm.replace("->", "_to_").replace(" ", "")
    plt.tight_layout(); plt.savefig(IMG / f"epd_world_disturbance_{safe}.png", dpi=120); plt.close()

print(f"\n[done] wrote to {IMG}:")
written = ["epd_overpressure_validation.png", "epd_overpressure_vs_distance.png",
           "epd_results_table.png", "epd_results_table.tex", "epd_overpressure_carpets.png",
           "epd_disturbance_heatmaps.png", "route_generation_after_mapping.png",
           "epd_lateral_overpressure.png"]
written += [f"epd_world_disturbance_{n.replace('->', '_to_').replace(' ', '')}.png" for n in names]
for fnm in written:
    print("        " + fnm)
