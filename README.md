# 🚚 Delivery Zone Redesign — Decision Support Prototype

Streamlit prototype for **"Redesigning Zoning Systems for Equitable and Efficient Last-Mile Delivery at Ninja Van"**
(Carlsson, Lim, Liu, Yu, Arntong & Tan, *INFORMS J. Applied Analytics* 55(5):412–423, 2025 —
https://doi.org/10.1287/inte.2025.0247).

The app reassigns customer locations to fixed delivery stations so that the **largest station work span is
minimised** (min–max equity objective). Zones are additively weighted Voronoi regions, and the weights come from a
dual subgradient method. Demand uncertainty is handled with SAA (average day) or a robust option (worst day).

---

## 1. Run it in VS Code (≈ 3 minutes)

**Prerequisites:** Python 3.10+ and VS Code with the *Python* extension (Microsoft).

1. Unzip the folder and open it in VS Code: **File → Open Folder… → `zoning_app`**
2. Open a terminal: **Terminal → New Terminal**
3. Create a virtual environment and install the packages:

   **Windows (PowerShell)**
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1        # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
   pip install -r requirements.txt
   ```
   **macOS / Linux**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
4. Launch:
   ```bash
   streamlit run app.py
   ```
   The browser opens at **http://localhost:8501**. Edits to the code reload automatically.

**Shortcuts:** run `run_app.bat` (Windows) or `./run_app.sh` (Mac/Linux), or press **F5** in VS Code
(`.vscode/launch.json` → "Run Streamlit app").
In VS Code, choose the interpreter with **Ctrl+Shift+P → Python: Select Interpreter → .venv**.

## 2. Deploy to share.streamlit.io (deliverable 3)

1. Push this folder to a public GitHub repository (`app.py` at the root).
2. Go to https://share.streamlit.io → **New app** → pick the repo, branch `main`, file `app.py` → **Deploy**.
3. Share the resulting `*.streamlit.app` URL.

---

## 3. What's in the app

| Tab | Purpose |
|---|---|
| 📘 Problem | Business problem, users, the paper's reported impact, decision flow chart |
| 📥 Input data | Stations (driver counts editable for what-if analysis), demand heatmap, daily volumes, CSV templates |
| 🗺️ Zones | Current vs optimised zone maps; download the new cell → station assignment |
| 📊 Results & KPIs | Max/std work span, worst day, driver hours, cost; per-station bars; convergence; out-of-sample box plot |
| 🧪 Test cases | 14 automated tests run live (coverage, non-overlap, contiguity, edge cases, management rules) + scenario comparison |
| 📐 Model logic | Sets/parameters, MIP-style formulation, AWVD, work-span formula, subgradient update, pseudocode |

**Sidebar inputs:** data source (3 hard-coded test cities or CSV upload), train/test days, operations
parameters (speed, circuity, service time, BHH β, vehicle capacity, sorting regression), optimisation
settings (SAA/Robust, iterations, step size, baseline type), business rules (driver cost, minimum orders per
station, work-span target).

## 4. Upload format

`stations.csv`
```
station_id,x_km,y_km,drivers
ST01,4.2,7.9,14
```
`orders.csv` (one row per order; optional `qty` column)
```
day,x_km,y_km
1,5.13,8.02
```
Samples are in `sample_data/`. Coordinates are planar km (project lat/long to UTM first). The last ⅓ of the
days are held out as test days.

## 5. Files

```
app.py            Streamlit UI (all tabs)
model.py          Optimisation engine: AWVD, work span (BHH), subgradient, KPIs, validation helpers
data.py           Test-city presets, synthetic generator, CSV parser
sample_data/      stations.csv, orders.csv (Test City A, 15 days)
.streamlit/       theme config
.vscode/          F5 launch config
```

## 6. Prototype vs. paper — be ready to explain

| Aspect | Paper (Ninja Van) | This prototype |
|---|---|---|
| Work span | VRP solved on historical orders | BHH continuous approximation (closed form, instant) |
| Distance | Rectilinear adjusted to road network | Rectilinear × circuity factor |
| Zone form | Additively weighted Voronoi | Same |
| Solver | Dual subgradient | Same idea: normalised work-span gap as the subgradient, step α₀/√t |
| Uncertainty | SAA / sample-robust | Same |
| Vehicles | Multi-vehicle mix (bikes, vans) | Homogeneous fleet with capacity Q, multiple trips allowed |
| Post-processing | Managers adjust for roads/rivers, min volumes | Flags for min orders and work-span target |

The demo data is synthetic, so the improvement percentages are illustrative. The paper reports about −20%
max work span in simulation and −6.6% average work span in the field pilot.
