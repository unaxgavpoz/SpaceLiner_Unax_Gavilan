# SpaceLiner Mission Designer

End-to-end framework for the design, optimisation and assessment of
point-to-point suborbital routes for the DLR-SART **SpaceLiner 7-3**.
For any origin-destination pair it generates a ranked set of physically
feasible ground tracks together with their environmental, safety and
economic figures of merit.

Author: Unax Gavilán Pérez · ESEIAAT-UPC · Master's in Computational
Engineering (MUEA).

---

## 1. Contents

```
SpaceLiner_Mission_Designer_Unax_Gavilán/
├── Code/                ← source code (all .py modules)
├── Database/            ← input data (CSV, XLSX, GHS-POP raster)
├── dist/SpaceLiner/     ← packaged executable (Windows)
├── requirements.txt     ← Python dependencies
├── README.md            ← this file
└── DEVELOPER_GUIDE.md   ← design rationale and build instructions
```

---

## 2. Running the application

You have two equivalent options. **Most evaluators will only need option A.**

### A. Packaged executable (no Python required)

1. Navigate to `dist/SpaceLiner/`.
2. Double-click **`SpaceLiner.exe`** (or run it from a terminal).

The application opens in about 5–10 seconds. The first time it processes a
route, the engine builds a downsampled cache of the population raster
(`.tif.ds50` files inside `Database/`); subsequent runs are faster.

### B. From source (requires Python ≥ 3.10)

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
python Code/desktop_spaceliner.py
```

---

## 3. Using the application

The window is split in two: a **control panel** on the left, and a
**visualisation area** with five tabs on the right.

### 3.1 Control panel

#### Scenario selector

* **Actual** — uses only spaceports that are operational today.
* **Optimistic** — includes spaceports under construction or planned.

The same database is filtered differently depending on which is selected.

#### Mission mode

* **Door-to-Door** — origin and destination are arbitrary cities. The system
  routes the passenger from the origin city to the nearest compatible
  spaceport, flies the SpaceLiner to the closest landing spaceport, and from
  there to the destination city by conventional transport. The result is
  compared with conventional aviation through the door-to-door cost model.
* **Port-to-Port** — origin and destination are spaceports directly. Used to
  study the SpaceLiner segment in isolation.

The two drop-downs underneath update accordingly: cities in Door-to-Door
mode, spaceports in Port-to-Port mode.

#### Conventional transport (Door-to-Door only)

Two extra drop-downs let the user pick the ground transport mode
(highway, train, etc.) from the origin city to the spaceport and from the
destination spaceport to the destination city. This affects the
door-to-door cost computation, not the SpaceLiner trajectory.

#### Objective weights

Four sliders set the relative importance of the four primary objectives:

| Slider     | What it minimises                                                     |
|------------|-----------------------------------------------------------------------|
| Population | Annoyed people from the sonic boom along the descent (EPD model)      |
| Heat       | Peak stagnation-point heat flux on the vehicle                        |
| Fuel       | Total propellant consumption                                          |
| Time       | Total flight time (gate-to-gate inside the SpaceLiner segment)        |

Weights are automatically normalised, so only their **relative** value
matters. The default `0.75 / 0.05 / 0.05 / 0.15` reflects the
public-acceptance-driven philosophy of the SpaceLiner concept.

#### "Calculate Trajectory & Physics" button

Starts the full pipeline:
1. Seed a few thousand candidate ground tracks.
2. Pre-screen by geometry and population (top 150 survive).
3. Evaluate full physics (atmosphere, heat, dynamic pressure, load factors)
   on each survivor.
4. Rank by the weighted multi-objective cost.
5. Populate the five visualisation tabs.

Total runtime is typically 30 s – 2 min depending on the route. Progress
is reported in the log box and a progress bar at the bottom of the panel.

### 3.2 Visualisation tabs

**🛰️ Spaceport Selection.** A 2-D world map with every spaceport in the
active scenario, colour-coded by operational role
(vertical-launch / horizontal-landing / both). Use it to verify that the
selected pair is sensible before running the analysis.

**🏆 Top 5 Summary.** Textual ranking of the five best routes returned by
the optimiser, with cost breakdown (population, peak heat, propellant,
time, abort coverage) and a pass/fail summary for each hard physical
constraint.

**📊 Telemetry.** Multi-panel dashboard of the selected (top-1) route:
altitude, velocity, Mach number, dynamic pressure, heat flux, axial and
normal load factors and angle of attack vs downrange distance. The
hard-constraint envelopes are overlaid as dashed lines, so any margin or
violation is visible at a glance.

**🛟 Abort Analysis.** The selected ground track is coloured **green**
where the rescue capsule can reach a safe landing site after an abort and
**red** where no site is reachable (blackout). Per-point footprint ellipses
are drawn at sampled positions, together with a marker on the nearest
reachable spaceport. The tab title reports the overall coverage
percentage and the longest blackout in kilometres.

**🚀 Booster Return.** Route-centric map of the booster recovery via
in-air capturing (IAC). It shows the SpaceLiner ascent track, the
**BECO** point (booster separation), the booster's reachable footprint
(circle of radius f<sub>p</sub> around BECO), and every runway inside
that footprint:
* a green ring around the launch site if RTLS is possible
  (return-to-launch-site),
* a cyan star on the closest runway as the recommended landing if not,
* small cyan dots for every alternative runway inside the footprint.

---

## 4. Companion tool: standalone route browser

The script `Code/route_browser.py` produces a self-contained HTML page
that lets you filter every candidate ground track the engine ever
evaluated for a given origin-destination pair. From a terminal with the
virtual environment activated:

```bash
python Code/route_browser.py --origin "Vandenberg" --dest "Overberg" \
                             --output routes.html
```

Open `routes.html` in any browser. Filters: exit azimuth, tension factor,
split parameter t<sub>split</sub>, and show-mode (all candidates / pre-selected /
top-5 / best 150 by geometric score). A clickable sidebar lists the route
geometric and physical scores; click any row to highlight that track on
the map.

---

## 5. Re-generating the spaceport database

`Database/spaceports_evaluated.csv` ships ready-to-use. To rebuild it from
the raw inputs (`SpacePorts_DB.xlsx`, `worldcities.csv`, GHS-POP raster),
run:

```bash
python Code/database_builder_spaceports.py
```

This recomputes, for every spaceport, its safe-azimuth corridor via
population ray-casting and writes the result back to
`spaceports_evaluated.csv`.

---

## 6. Troubleshooting

**The executable does not open.** Make sure `Database/` is next to
`SpaceLiner.exe` (not inside another folder). Open a terminal in
`dist/SpaceLiner/` and run `SpaceLiner.exe` from there to see the error
message.

**"Database file 'X.csv' not found".** The `Database/` folder is missing
or in the wrong place. It must sit alongside the executable.

**The map tabs are blank.** This usually means the Qt WebEngine component
is missing. Re-build the executable with the command in
`DEVELOPER_GUIDE.md` §3.2.

**The first analysis is very slow.** The first time the engine opens the
population raster it builds a downsampled cache (`.tif.ds50` files).
Subsequent runs reuse the cache and are 10× faster.

---

## 7. License and citation

This project is the result of an undergraduate thesis at ESEIAAT-UPC.
Please cite as:

> Gavilán Pérez, U. (2026). *SpaceLiner Mission Designer: a Python
> framework for the design, optimisation and assessment of point-to-point
> suborbital routes.* Master's thesis, ESEIAAT-UPC.

The GHS-POP raster (E. Schiavina, M., Freire, S., MacManus, K., 2023) is
distributed under the European Commission's Open Data licence and must be
re-downloaded from the official source for redistribution.
