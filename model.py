"""
model.py — Zoning optimisation engine
=====================================
Prototype of the zoning model in Carlsson et al. (2025),
"Redesigning Zoning Systems for Equitable and Efficient Last-Mile Delivery at Ninja Van",
INFORMS Journal on Applied Analytics 55(5):412-423.

Decision:   assign every grid cell (customer location) of the service region to exactly one
            delivery station  ->  zones R_1..R_K
Objective:  minimise the maximum station work span   min_R  max_k  Workspan(d, p_k, R_k)
Constraints: coverage (every cell assigned) and non-overlap (exactly one station per cell)
Zone shape: additively weighted Voronoi diagram (AWVD)
            cell x -> argmin_k [ dist(x, p_k) + w_k ]
Solver:     dual subgradient on the weights w (overloaded station -> raise w_k -> zone shrinks)
Uncertainty: SAA (average work span over N demand days) or sample-robust (worst day)

Work span is approximated in closed form (BHH continuous approximation) instead of solving a
VRP each iteration — this keeps the prototype interactive. The paper solves VRPs on historical
orders; swapping `compute_workspan` for a VRP solver is the production upgrade path.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------------------------------
@dataclass
class OpsParams:
    speed_kmph: float = 22.0          # average driving speed inside city
    circuity: float = 1.25            # road-network factor applied to rectilinear distance
    service_min: float = 5.0          # on-site service time per order (paper: 5 min)
    bhh_beta: float = 0.92            # BHH constant for rectilinear tours
    van_capacity: int = 60            # orders per vehicle trip
    sort_fixed_min: float = 45.0      # fixed station sorting / loading time
    sort_per_order_min: float = 0.06  # marginal sorting time per order (regression slope)


@dataclass
class OptParams:
    method: str = "SAA"               # "SAA" or "Robust"
    iterations: int = 60
    step_km: float = 1.5              # initial subgradient step (km of weight shift)
    tol: float = 0.005                # stop when relative spread < tol


@dataclass
class Instance:
    """A zoning instance: grid of cells, stations, demand scenarios."""
    cell_xy: np.ndarray               # (C, 2) cell centres, km
    cell_area: float                  # km^2 per cell
    grid_shape: tuple                 # (ny, nx)
    stations: pd.DataFrame            # station_id, x_km, y_km, drivers
    demand_train: np.ndarray          # (N_train, C) orders per cell per day
    demand_test: np.ndarray           # (N_test, C)
    name: str = "instance"

    @property
    def K(self) -> int:
        return len(self.stations)

    @property
    def C(self) -> int:
        return self.cell_xy.shape[0]


@dataclass
class Result:
    weights: np.ndarray
    assign: np.ndarray                # (C,) station index per cell
    history: pd.DataFrame             # iteration log
    converged_at: int | None = None
    extra: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------------------------
def distance_matrix(inst: Instance, ops: OpsParams) -> np.ndarray:
    """(C, K) road distance in km: rectilinear * circuity."""
    st = inst.stations[["x_km", "y_km"]].to_numpy()
    d = np.abs(inst.cell_xy[:, None, 0] - st[None, :, 0]) + np.abs(inst.cell_xy[:, None, 1] - st[None, :, 1])
    return d * ops.circuity


def awvd_assign(dist: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Additively weighted Voronoi assignment: cell -> argmin_k dist + w_k."""
    return np.argmin(dist + w[None, :], axis=1)


# ----------------------------------------------------------------------------------------------
# Work span (BHH continuous approximation)
# ----------------------------------------------------------------------------------------------
def compute_workspan(assign: np.ndarray, demand: np.ndarray, dist: np.ndarray,
                     inst: Instance, ops: OpsParams) -> dict:
    """
    For every day n and station k returns work span (minutes) and components.
      orders n_k       = sum of demand in zone
      area A_k         = cells * cell_area
      per driver:      m = n_k / D_k orders over sub-area A_k / D_k
      trips            = ceil(m / capacity)
      tour km (BHH)    = beta * sqrt( (A_k/D_k) * m ) * circuity
      line-haul km     = 2 * trips * (demand-weighted mean depot distance)
      driver minutes   = km / speed * 60 + m * service
      sorting minutes  = sort_fixed + sort_per_order * n_k
      WORK SPAN        = sorting + driver delivery time
    """
    K = inst.K
    C = inst.C
    onehot = np.zeros((C, K))
    onehot[np.arange(C), assign] = 1.0
    drivers = inst.stations["drivers"].to_numpy(dtype=float)

    orders = demand @ onehot                                    # (N, K)
    area = onehot.sum(axis=0) * inst.cell_area                  # (K,)
    d_assigned = dist[np.arange(C), assign]                     # (C,)
    lh_sum = (demand * d_assigned[None, :]) @ onehot            # (N, K)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_lh = np.where(orders > 0, lh_sum / orders, 0.0)

    m = orders / drivers[None, :]
    trips = np.maximum(1, np.ceil(m / ops.van_capacity))
    tour_km = ops.bhh_beta * np.sqrt((area[None, :] / drivers[None, :]) * m) * ops.circuity
    linehaul_km = 2 * trips * mean_lh
    driver_min = (tour_km + linehaul_km) / ops.speed_kmph * 60 + m * ops.service_min
    driver_min = np.where(orders > 0, driver_min, 0.0)
    sort_min = ops.sort_fixed_min + ops.sort_per_order_min * orders
    workspan = sort_min + driver_min

    return dict(workspan=workspan, orders=orders, area=area, driver_min=driver_min,
                sort_min=sort_min, tour_km=tour_km, linehaul_km=linehaul_km, trips=trips)


def aggregate(ws: np.ndarray, method: str) -> np.ndarray:
    """SAA -> mean over days, Robust -> worst day."""
    return ws.mean(axis=0) if method == "SAA" else ws.max(axis=0)


# ----------------------------------------------------------------------------------------------
# Optimiser: dual subgradient on AWVD weights
# ----------------------------------------------------------------------------------------------
def optimise(inst: Instance, ops: OpsParams, opt: OptParams, w0: np.ndarray | None = None) -> Result:
    dist = distance_matrix(inst, ops)
    w = np.zeros(inst.K) if w0 is None else w0.astype(float).copy()
    best = (np.inf, w.copy())
    log = []
    converged = None
    for it in range(opt.iterations):
        assign = awvd_assign(dist, w)
        W = aggregate(compute_workspan(assign, inst.demand_train, dist, inst, ops)["workspan"], opt.method)
        active = np.bincount(assign, minlength=inst.K) > 0
        mean_w = W[active].mean()
        spread = (W.max() - W[active].min()) / mean_w
        log.append(dict(iteration=it, max_workspan=W.max(), mean_workspan=mean_w,
                        std_workspan=W[active].std(), spread=spread))
        if W.max() < best[0]:
            best = (W.max(), w.copy())
        if spread < opt.tol:
            converged = it
            break
        # subgradient: G_k ∝ normalised work span of zone k minus average
        g = (W - mean_w) / mean_w
        step = opt.step_km / np.sqrt(it + 1)
        w = w + step * g
        w = w - w.mean()                      # weights are translation-invariant
    w_best = best[1]
    return Result(weights=w_best, assign=awvd_assign(dist, w_best),
                  history=pd.DataFrame(log), converged_at=converged)


def baseline(inst: Instance, ops: OpsParams, kind: str = "legacy", seed: int = 7) -> Result:
    """Current zoning. 'nearest' = plain Voronoi; 'legacy' = manually drawn (random distortions)."""
    dist = distance_matrix(inst, ops)
    if kind == "nearest":
        w = np.zeros(inst.K)
    else:
        rng = np.random.default_rng(seed)
        w = rng.normal(0, 0.8, inst.K)
    return Result(weights=w, assign=awvd_assign(dist, w), history=pd.DataFrame())


# ----------------------------------------------------------------------------------------------
# Evaluation & KPIs
# ----------------------------------------------------------------------------------------------
def station_table(res: Result, demand: np.ndarray, inst: Instance, ops: OpsParams) -> pd.DataFrame:
    dist = distance_matrix(inst, ops)
    out = compute_workspan(res.assign, demand, dist, inst, ops)
    df = inst.stations[["station_id", "drivers"]].copy()
    df["cells"] = np.bincount(res.assign, minlength=inst.K)
    df["area_km2"] = out["area"].round(2)
    df["avg_orders_day"] = out["orders"].mean(0).round(1)
    df["orders_per_driver"] = (df["avg_orders_day"] / df["drivers"]).round(1)
    df["avg_driver_time_min"] = out["driver_min"].mean(0).round(1)
    df["avg_workspan_min"] = out["workspan"].mean(0).round(1)
    df["worst_day_workspan_min"] = out["workspan"].max(0).round(1)
    df["weight_w"] = res.weights.round(3)
    return df


def kpis(tbl: pd.DataFrame, driver_cost_hr: float, days_per_month: int = 30) -> dict:
    active = tbl[tbl["cells"] > 0]
    total_driver_hrs = (tbl["avg_driver_time_min"] * tbl["drivers"]).sum() / 60
    return {
        "Max avg work span (min)": tbl["avg_workspan_min"].max(),
        "Mean work span (min)": active["avg_workspan_min"].mean(),
        "Std dev work span (min)": active["avg_workspan_min"].std(ddof=0),
        "Worst-day work span (min)": tbl["worst_day_workspan_min"].max(),
        "Avg driver delivery time (min)": np.average(tbl["avg_driver_time_min"], weights=tbl["drivers"]),
        "Total driver hours / day": total_driver_hrs,
        "Driver cost / month": total_driver_hrs * driver_cost_hr * days_per_month,
    }


# ----------------------------------------------------------------------------------------------
# Validation helpers (used by Test Cases tab)
# ----------------------------------------------------------------------------------------------
def zone_components(assign: np.ndarray, grid_shape: tuple, K: int) -> np.ndarray:
    """Number of 4-connected components per zone on the grid (1 = contiguous)."""
    ny, nx = grid_shape
    lab = assign.reshape(ny, nx)
    seen = np.zeros_like(lab, dtype=bool)
    comps = np.zeros(K, dtype=int)
    for i in range(ny):
        for j in range(nx):
            if seen[i, j]:
                continue
            k = lab[i, j]
            comps[k] += 1
            q = deque([(i, j)])
            seen[i, j] = True
            while q:
                a, b = q.popleft()
                for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    u, v = a + da, b + db
                    if 0 <= u < ny and 0 <= v < nx and not seen[u, v] and lab[u, v] == k:
                        seen[u, v] = True
                        q.append((u, v))
    return comps


def depot_in_own_zone(res: Result, inst: Instance) -> np.ndarray:
    """True if the cell containing each station's depot is assigned to that station."""
    st = inst.stations[["x_km", "y_km"]].to_numpy()
    idx = np.argmin(((inst.cell_xy[:, None, :] - st[None, :, :]) ** 2).sum(-1), axis=0)
    return res.assign[idx] == np.arange(inst.K)
