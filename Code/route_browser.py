"""
================================================================================
 SPACELINER -- ROUTE BROWSER (standalone, English)
================================================================================

Generates a self-contained interactive HTML page that lets you SEE and FILTER
every route the engine evaluates for a given origin -> destination pair:
    * world map with all candidate ground tracks,
    * filters by show-mode (all / pre-selected / top-5 / best-150),
      by exit azimuth and by tension factor,
    * a clickable sidebar with per-route geometry & score breakdown,
    * colour coding: discarded / pre-selected / invalid by physics / top-5.

How it works
------------
This is a thin viewer-only script. It NEVER touches the physics: it just calls
`route_generator_spaceliner.run_full_analysis(...)` (the existing engine, in
whatever updated state it is) and intercepts the data the engine prepares for
its own debug HTML.  We then re-render that data in a clean English page.

Hook
----
The interception is done by monkey-patching `_generate_debug_routes_html` in
`route_generator_spaceliner`. If the engine no longer exposes that function we
fall back to a polite error message; in that case the easiest fix is to leave
the function in place (it is the data sink the engine already uses).

Usage
-----
    python route_browser.py --origin "Vandenberg SFB" --dest "Overberg"
    python route_browser.py --origin "Vandenberg SFB" --dest "Overberg" \
        --w-pop 0.75 --w-heat 0.05 --w-fuel 0.05 --w-time 0.15 \
        --output ../Images/route_browser.html

The origin/destination are resolved from `Database/spaceports_evaluated.csv`
by case-insensitive substring match on the Name column. Pass `--list` to print
the available spaceports.
================================================================================
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import warnings
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


# ----------------------------------------------------------------------------
# Spaceport database access
# ----------------------------------------------------------------------------
def _db_path(filename: str) -> str:
    base = os.path.dirname(os.path.abspath(__file__))
    p = os.path.abspath(os.path.join(base, "..", "Database", filename))
    if not os.path.exists(p):
        raise FileNotFoundError(f"Could not find '{filename}' at {p}")
    return p


def _load_spaceports() -> pd.DataFrame:
    return pd.read_csv(_db_path("spaceports_evaluated.csv"), sep=";")


def resolve_spaceport(name_or_substr: str, df: pd.DataFrame) -> Dict[str, Any]:
    """Resolve a spaceport by case-insensitive substring match on Name."""
    needle = name_or_substr.lower().strip()
    matches = df[df["Name"].str.lower().str.contains(needle, na=False)]
    if matches.empty:
        raise SystemExit(f"No spaceport matches '{name_or_substr}'. "
                         "Use --list to see available names.")
    if len(matches) > 1:
        names = ", ".join(matches["Name"].tolist()[:8])
        raise SystemExit(f"Ambiguous spaceport '{name_or_substr}'. "
                         f"Matches: {names}{'...' if len(matches) > 8 else ''}")
    r = matches.iloc[0]
    return {
        "Name":        str(r["Name"]),
        "Lat":         float(r["Lat"]),
        "Lon":         float(r["Lon"]),
        "Min_Azimuth": float(r["Min_Azimuth"]),
        "Max_Azimuth": float(r["Max_Azimuth"]),
    }


# ----------------------------------------------------------------------------
# Engine hook: capture all the data the engine already builds for the browser
# ----------------------------------------------------------------------------
def _capture_engine_data(sp_ori: Dict, sp_des: Dict,
                         lat_o: float, lon_o: float,
                         lat_d: float, lon_d: float, is_door: bool,
                         weights: Tuple[float, float, float, float],
                         ) -> Dict[str, Any]:
    """
    Runs the engine on (sp_ori, sp_des) with `weights` and returns a dict with
    every candidate route, the pre-selected subset, the final top-5 and the
    physics telemetry. The engine itself is NEVER modified -- we just intercept
    its debug-HTML hook to grab the data it already passes there.
    """
    import route_generator_spaceliner as rg

    if not hasattr(rg, "_generate_debug_routes_html"):
        raise SystemExit(
            "route_generator_spaceliner does not expose "
            "`_generate_debug_routes_html`. Add (or re-enable) that function in "
            "the engine -- it is the data sink this viewer attaches to.")

    captured: Dict[str, Any] = {}

    def _intercept(candidates, best_candidates, top_5, telemetry_batch,
                   sp_ori_dict, sp_des_dict,
                   w_pop, w_heat, w_fuel, w_time,
                   direct_dist, output_path):
        captured["candidates"] = candidates
        captured["best_candidates"] = best_candidates
        captured["top_5"] = top_5
        captured["telemetry_batch"] = telemetry_batch
        captured["sp_ori"] = sp_ori_dict
        captured["sp_des"] = sp_des_dict
        captured["weights"] = (w_pop, w_heat, w_fuel, w_time)
        captured["direct_dist"] = direct_dist
        # we intentionally do NOT write the engine's own debug HTML

    original = rg._generate_debug_routes_html
    rg._generate_debug_routes_html = _intercept
    try:
        with tempfile.TemporaryDirectory() as tmpd:
            rg.run_full_analysis(
                sp_ori, sp_des, lat_o, lon_o, lat_d, lon_d, is_door, tmpd,
                w_pop=weights[0], w_heat=weights[1],
                w_fuel=weights[2], w_time=weights[3],
            )
    finally:
        rg._generate_debug_routes_html = original

    if not captured:
        raise SystemExit("The engine ran but the debug hook was not called -- "
                         "no candidates to display.")
    return captured


# ----------------------------------------------------------------------------
# Build the routes/info JSON the page consumes
# ----------------------------------------------------------------------------
def _build_routes_payload(cap: Dict[str, Any]) -> Tuple[List[Dict], Dict]:
    candidates       = cap["candidates"]
    best_candidates  = cap["best_candidates"]
    top_5            = cap["top_5"]
    telemetry_batch  = cap["telemetry_batch"]
    sp_ori, sp_des   = cap["sp_ori"], cap["sp_des"]
    w_pop, w_heat, w_fuel, w_time = cap["weights"]
    direct_dist      = cap["direct_dist"]

    sel_keys = {(round(c["lat"], 4), round(c["lon"], 4),
                 round(c["tension"], 4),
                 round(c.get("t_split", 0.5), 4)) for c in best_candidates}
    top5_names = {name for name, _ in top_5}

    routes: List[Dict] = []
    for c in candidates:
        key = (round(c["lat"], 4), round(c["lon"], 4),
               round(c["tension"], 4),
               round(c.get("t_split", 0.5), 4))
        is_selected = key in sel_keys
        traj_name = (f"Route_[{c['lat']:.0f},{c['lon']:.0f}]"
                     f"_T{c['tension']:.2f}_S{c.get('t_split', 0.5):.2f}")
        is_top5 = traj_name in top5_names

        fail_reasons: List[str] = []
        is_valid = False
        if traj_name in telemetry_batch:
            tel = telemetry_batch[traj_name]
            fail_reasons = list(tel.get("Fail_Reasons", []))
            is_valid = bool(tel.get("IsValid", False))
        elif is_selected:
            fail_reasons = ["Dynamic geometric crash (curvature infeasible)"]

        routes.append({
            "lats":         c["debug_lats"],
            "lons":         c["debug_lons"],
            "az_exit":      round(c["az_salida"], 1),
            "tension":      round(c["tension"], 2),
            "t_split":      round(c.get("t_split", 0.5), 2),
            "mid_lat":      round(c["lat"], 2),
            "mid_lon":      round(c["lon"], 2),
            "score":        round(c["score"], 2),
            "norm_dist":    round(c["norm_dist"], 3),
            "pop_penalty":  round(c["pop_penalty"], 1),
            "land_penalty": int(c["land_penalty"]),
            "selected":     is_selected,
            "top5":         is_top5,
            "valid":        is_valid,
            "fail_reasons": fail_reasons,
        })

    routes.sort(key=lambda r: r["score"])

    info = {
        "origin_name": sp_ori.get("Name", "Origin"),
        "origin_lat":  float(sp_ori["Lat"]),
        "origin_lon":  float(sp_ori["Lon"]),
        "dest_name":   sp_des.get("Name", "Destination"),
        "dest_lat":    float(sp_des["Lat"]),
        "dest_lon":    float(sp_des["Lon"]),
        "direct_dist": round(float(direct_dist), 1),
        "weights":     {"pop": w_pop, "heat": w_heat,
                        "fuel": w_fuel, "time": w_time},
        "total":       len(routes),
        "preselected": sum(1 for r in routes if r["selected"]),
        "top5":        sum(1 for r in routes if r["top5"]),
        "invalid":     sum(1 for r in routes if r["selected"] and not r["valid"]),
    }
    return routes, info


# ----------------------------------------------------------------------------
# HTML viewer (Plotly natural-earth + sidebar + filters; all client-side)
# ----------------------------------------------------------------------------
_HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>SpaceLiner -- Route Browser</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  body { font-family: -apple-system, system-ui, sans-serif; margin: 0;
         background: #0f172a; color: #e2e8f0; }
  .header { padding: 14px 22px; background: #1e293b; border-bottom: 1px solid #334155; }
  .header h1 { margin: 0 0 6px 0; font-size: 17px; font-weight: 600; }
  .header .meta { font-size: 13px; color: #cbd5e1; }
  .header .legend { margin-top: 10px; font-size: 12px; color: #94a3b8; }
  .legend span { margin-right: 16px; }
  .dot { display: inline-block; width: 14px; height: 3px; vertical-align: middle; margin-right: 4px; }
  .controls { padding: 10px 22px; background: #1e293b; border-bottom: 1px solid #334155;
              display: flex; gap: 14px; flex-wrap: wrap; align-items: center; font-size: 13px; }
  .controls label { display: flex; flex-direction: column; gap: 3px; color: #94a3b8; }
  .controls select, .controls input { background: #0f172a; color: #e2e8f0;
                                      border: 1px solid #334155; padding: 4px 8px;
                                      border-radius: 4px; font-size: 13px; min-width: 110px; }
  .controls button { background: #3b82f6; color: white; border: none; padding: 6px 14px;
                     border-radius: 4px; cursor: pointer; font-size: 13px; }
  .controls button:hover { background: #2563eb; }
  .layout { display: grid; grid-template-columns: 1fr 380px; gap: 0;
            height: calc(100vh - 200px); }
  #map { width: 100%; height: 100%; }
  .sidebar { background: #1e293b; border-left: 1px solid #334155; overflow-y: auto; }
  .route-row { padding: 10px 14px; border-bottom: 1px solid #334155; cursor: pointer;
               font-size: 12px; transition: background 0.1s; }
  .route-row:hover { background: #334155; }
  .route-row.active { background: #1e40af; }
  .route-row.selected-mark { border-left: 3px solid #f59e0b; }
  .route-row.top5-mark      { border-left: 3px solid #10b981; }
  .route-row.invalid-mark   { opacity: 0.6; }
  .route-row .title { font-weight: 600; margin-bottom: 4px; }
  .route-row .stats { color: #94a3b8; font-size: 11px; line-height: 1.5; }
  .badge { display: inline-block; padding: 1px 6px; border-radius: 3px; font-size: 10px;
           margin-left: 4px; font-weight: 600; vertical-align: top; }
  .badge.sel { background: #f59e0b; color: #000; }
  .badge.t5  { background: #10b981; color: #000; }
  .badge.inv { background: #ef4444; color: #fff; }
  #visible-count { margin-left: auto; color: #94a3b8; font-size: 12px; }
</style></head>
<body>
<div class="header">
  <h1>SpaceLiner &mdash; route browser</h1>
  <div class="meta" id="info"></div>
  <div class="legend">
    <span><span class="dot" style="background: #475569; height: 1px;"></span> Discarded by geometric pre-screening</span>
    <span><span class="dot" style="background: #f59e0b;"></span> Pre-selected for physics evaluation</span>
    <span><span class="dot" style="background: #10b981;"></span> Final top-5</span>
    <span><span class="dot" style="background: #ef4444;"></span> Physically invalid</span>
  </div>
</div>
<div class="controls">
  <label>Show
    <select id="show-mode">
      <option value="all">All routes</option>
      <option value="selected">Pre-selected (top 150)</option>
      <option value="top5">Top 5 only</option>
      <option value="best150">Best 150 by geometric score</option>
    </select>
  </label>
  <label>Exit azimuth
    <select id="filter-az"><option value="">All</option></select>
  </label>
  <label>Tension
    <select id="filter-t"><option value="">All</option></select>
  </label>
  <label>t_split
    <select id="filter-s"><option value="">All</option></select>
  </label>
  <button id="reset-btn">Reset</button>
  <span id="visible-count"></span>
</div>
<div class="layout">
  <div id="map"></div>
  <div class="sidebar" id="sidebar"></div>
</div>
<script>
const ROUTES = __ROUTES_JSON__;
const INFO   = __INFO_JSON__;

const fmt = n => Number.isInteger(n) ? n : n.toLocaleString(undefined, {maximumFractionDigits: 2});
document.getElementById('info').innerHTML =
  `<b>${INFO.origin_name}</b> (${INFO.origin_lat.toFixed(2)}, ${INFO.origin_lon.toFixed(2)}) `
  + `&rarr; <b>${INFO.dest_name}</b> (${INFO.dest_lat.toFixed(2)}, ${INFO.dest_lon.toFixed(2)}) `
  + `&middot; great-circle ${INFO.direct_dist} km &middot; `
  + `weights pop=${INFO.weights.pop} heat=${INFO.weights.heat} fuel=${INFO.weights.fuel} time=${INFO.weights.time} &middot; `
  + `<b>${INFO.total}</b> candidates &middot; <b>${INFO.preselected}</b> pre-selected &middot; `
  + `<b>${INFO.top5}</b> in top-5 &middot; <b>${INFO.invalid}</b> invalid by physics`;

const azs = [...new Set(ROUTES.map(r => r.az_exit))].sort((a,b)=>a-b);
const ts  = [...new Set(ROUTES.map(r => r.tension))].sort((a,b)=>a-b);
const ss  = [...new Set(ROUTES.map(r => r.t_split))].sort((a,b)=>a-b);
const azSel = document.getElementById('filter-az');
const tSel  = document.getElementById('filter-t');
const sSel  = document.getElementById('filter-s');
azs.forEach(a => { const o=document.createElement('option'); o.value=a; o.textContent=a+'\u00b0'; azSel.appendChild(o); });
ts.forEach(t  => { const o=document.createElement('option'); o.value=t; o.textContent=t.toFixed(2); tSel.appendChild(o); });
ss.forEach(s  => { const o=document.createElement('option'); o.value=s; o.textContent=s.toFixed(2); sSel.appendChild(o); });

let activeIdx = -1;

function splitAntimeridian(lats, lons) {
  const outLats = [lats[0]], outLons = [lons[0]];
  for (let i = 1; i < lats.length; i++) {
    if (Math.abs(lons[i] - lons[i-1]) > 180) { outLats.push(null); outLons.push(null); }
    outLats.push(lats[i]); outLons.push(lons[i]);
  }
  return { lats: outLats, lons: outLons };
}

function getVisible() {
  const mode = document.getElementById('show-mode').value;
  const azF  = document.getElementById('filter-az').value;
  const tF   = document.getElementById('filter-t').value;
  const sF   = document.getElementById('filter-s').value;
  let v = ROUTES.map((r, i) => ({...r, originalIdx: i}));
  if      (mode === 'selected') v = v.filter(r => r.selected);
  else if (mode === 'top5')     v = v.filter(r => r.top5);
  else if (mode === 'best150')  v = v.slice(0, 150);
  if (azF !== '') v = v.filter(r => r.az_exit == azF);
  if (tF  !== '') v = v.filter(r => r.tension == tF);
  if (sF  !== '') v = v.filter(r => r.t_split == sF);
  return v;
}

function renderMap() {
  const visible = getVisible();
  const traces = [];

  visible.forEach((r, idx) => {
    let color = '#475569', width = 0.9, opacity = 0.45;
    if (r.selected && !r.valid)      { color = '#7f1d1d'; width = 0.9; opacity = 0.35; }
    else if (r.selected)             { color = '#f59e0b'; width = 1.4; opacity = 0.85; }
    if (r.top5)                      { color = '#10b981'; width = 2.4; opacity = 1.0; }
    if (idx === activeIdx)           { color = '#3b82f6'; width = 3.2; opacity = 1.0; }

    const { lats, lons } = splitAntimeridian(r.lats, r.lons);
    traces.push({
      type: 'scattergeo', mode: 'lines',
      lat: lats, lon: lons,
      line: { color, width },
      opacity, hoverinfo: 'skip', showlegend: false,
      customdata: [r.originalIdx],
    });
  });

  traces.push({
    type: 'scattergeo', mode: 'markers+text',
    lat: [INFO.origin_lat, INFO.dest_lat],
    lon: [INFO.origin_lon, INFO.dest_lon],
    marker: { size: 12, color: ['#22d3ee', '#a78bfa'], symbol: ['circle', 'square'],
              line: { width: 1, color: '#0f172a' } },
    text: [INFO.origin_name, INFO.dest_name],
    textposition: 'top center',
    textfont: { color: '#e2e8f0', size: 11 },
    showlegend: false, hoverinfo: 'text',
  });

  const layout = {
    geo: {
      projection: { type: 'natural earth' },
      showland: true,    landcolor:    '#1e293b',
      showcountries: true, countrycolor:'#334155',
      showocean: true,   oceancolor:   '#0f172a',
      bgcolor: '#0f172a', framecolor: '#334155',
    },
    paper_bgcolor: '#0f172a',
    margin: { l: 0, r: 0, t: 0, b: 0 },
    showlegend: false,
  };

  Plotly.newPlot('map', traces, layout, { displayModeBar: false, responsive: true });
  document.getElementById('visible-count').textContent =
      `${visible.length} routes shown`;
  renderSidebar(visible);
}

function renderSidebar(visible) {
  const sb = document.getElementById('sidebar');
  sb.innerHTML = '';
  visible.slice(0, 200).forEach((r, idx) => {
    const div = document.createElement('div');
    div.className = 'route-row';
    if (r.selected && !r.valid) div.classList.add('invalid-mark');
    else if (r.selected)        div.classList.add('selected-mark');
    if (r.top5)                 div.classList.add('top5-mark');
    if (idx === activeIdx)      div.classList.add('active');

    let badges = '';
    if (r.top5)                          badges += '<span class="badge t5">TOP5</span>';
    else if (r.selected && !r.valid)     badges += '<span class="badge inv">INVALID</span>';
    else if (r.selected)                 badges += '<span class="badge sel">PRE-SEL</span>';

    const failTxt = (r.selected && r.fail_reasons.length > 0)
        ? `<br><span style="color:#ef4444;font-weight:600;">&#9888; Fail reasons: ${r.fail_reasons.join(', ')}</span>`
        : '';

    div.innerHTML = `
      <div class="title">#${idx+1} &middot; az=${r.az_exit}&deg; &middot; T=${r.tension} &middot; t_split=${r.t_split}${badges}</div>
      <div class="stats">
        geometric score: ${fmt(r.score)}<br>
        ratio: ${r.norm_dist} &middot; pop pen: ${r.pop_penalty} &middot; land pen: ${r.land_penalty}<br>
        magnet @ (${r.mid_lat}, ${r.mid_lon})
        ${failTxt}
      </div>`;
    div.addEventListener('click', () => { activeIdx = idx; renderMap(); });
    sb.appendChild(div);
  });
  if (visible.length > 200) {
    const more = document.createElement('div');
    more.className = 'route-row';
    more.style.color = '#64748b';
    more.textContent = `... and ${visible.length - 200} more`;
    sb.appendChild(more);
  }
}

['show-mode', 'filter-az', 'filter-t', 'filter-s'].forEach(id => {
  document.getElementById(id).addEventListener('change',
      () => { activeIdx = -1; renderMap(); });
});
document.getElementById('reset-btn').addEventListener('click', () => {
  document.getElementById('show-mode').value = 'all';
  document.getElementById('filter-az').value = '';
  document.getElementById('filter-t').value = '';
  document.getElementById('filter-s').value = '';
  activeIdx = -1; renderMap();
});

renderMap();
</script>
</body></html>
"""


def write_viewer(routes: List[Dict], info: Dict, output_path: str) -> None:
    html = _HTML.replace("__ROUTES_JSON__", json.dumps(routes))
    html = html.replace("__INFO_JSON__", json.dumps(info))
    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)


# ----------------------------------------------------------------------------
# Main API + CLI
# ----------------------------------------------------------------------------
def make_route_browser(origin: str, dest: str,
                       output_path: str,
                       weights: Tuple[float, float, float, float] = (0.75, 0.05, 0.05, 0.15),
                       ) -> str:
    """Compute & write the interactive HTML browser; returns the output path."""
    df = _load_spaceports()
    sp_ori = resolve_spaceport(origin, df)
    sp_des = resolve_spaceport(dest, df)
    print(f"[run] origin={sp_ori['Name']} ({sp_ori['Lat']:.2f}, {sp_ori['Lon']:.2f})  "
          f"dest={sp_des['Name']} ({sp_des['Lat']:.2f}, {sp_des['Lon']:.2f})")
    print(f"[run] weights pop={weights[0]} heat={weights[1]} "
          f"fuel={weights[2]} time={weights[3]}")
    cap = _capture_engine_data(sp_ori, sp_des,
                               sp_ori["Lat"], sp_ori["Lon"],
                               sp_des["Lat"], sp_des["Lon"], False, weights)
    routes, info = _build_routes_payload(cap)
    write_viewer(routes, info, output_path)
    print(f"[done] {len(routes)} candidates  ->  {output_path}")
    print(f"       pre-selected: {info['preselected']} | top-5: {info['top5']} | "
          f"invalid by physics: {info['invalid']}")
    return output_path


def _cli() -> None:
    p = argparse.ArgumentParser(description="SpaceLiner interactive route browser (English).")
    p.add_argument("--origin", help="Origin spaceport (substring of Name).")
    p.add_argument("--dest",   help="Destination spaceport (substring of Name).")
    p.add_argument("--output", default="route_browser.html",
                   help="Output HTML path (default: ./route_browser.html).")
    p.add_argument("--w-pop",  type=float, default=0.75)
    p.add_argument("--w-heat", type=float, default=0.05)
    p.add_argument("--w-fuel", type=float, default=0.05)
    p.add_argument("--w-time", type=float, default=0.15)
    p.add_argument("--list", action="store_true",
                   help="List the available spaceports and exit.")
    args = p.parse_args()

    if args.list:
        df = _load_spaceports()
        for n in df["Name"].tolist():
            print(n)
        return

    if not (args.origin and args.dest):
        p.error("--origin and --dest are required (or pass --list).")

    make_route_browser(args.origin, args.dest, args.output,
                       weights=(args.w_pop, args.w_heat, args.w_fuel, args.w_time))


if __name__ == "__main__":
    _cli()
