"""
data.py — Input data: hard-coded test cities, synthetic generator, CSV upload parser.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from model import Instance

# Hard-coded sample scenarios (prototype test data)
PRESETS = {
    "Test City A — Ninja Van-like (12 stations, dense core)": dict(
        width=24, height=18, grid=48, n_stations=12, hotspots=[(8, 9, 2.0, 1.0), (15, 11, 3.0, 0.6), (19, 4, 2.5, 0.35)],
        base=0.15, daily_orders=7000, cv=0.18, seed=11),
    "Test City B — Suburban sprawl (8 stations)": dict(
        width=30, height=24, grid=45, n_stations=8, hotspots=[(6, 6, 4.0, 0.5), (24, 18, 5.0, 0.5)],
        base=0.45, daily_orders=4200, cv=0.25, seed=5),
    "Test City C — Uniform demand (6 stations, sanity check)": dict(
        width=16, height=16, grid=40, n_stations=6, hotspots=[], base=1.0,
        daily_orders=3200, cv=0.05, seed=3),
}


def _grid(width, height, n):
    nx = n
    ny = max(4, int(round(n * height / width)))
    xs = (np.arange(nx) + 0.5) * width / nx
    ys = (np.arange(ny) + 0.5) * height / ny
    X, Y = np.meshgrid(xs, ys)
    cell_xy = np.column_stack([X.ravel(), Y.ravel()])
    return cell_xy, (width / nx) * (height / ny), (ny, nx)


def generate(width, height, grid, n_stations, hotspots, base, daily_orders, cv, seed,
             train_days=20, test_days=10, name="synthetic") -> Instance:
    rng = np.random.default_rng(seed)
    cell_xy, cell_area, shape = _grid(width, height, grid)

    # demand intensity surface: uniform base + Gaussian hotspots (x, y, sigma, weight)
    lam = np.full(len(cell_xy), base)
    for hx, hy, s, wgt in hotspots:
        lam += wgt * 10 * np.exp(-((cell_xy[:, 0] - hx) ** 2 + (cell_xy[:, 1] - hy) ** 2) / (2 * s ** 2))
    lam = lam / lam.sum()

    # stations: spread with min separation (existing network, fixed)
    pts = []
    tries = 0
    min_sep = 0.55 * np.sqrt(width * height / n_stations)
    while len(pts) < n_stations and tries < 5000:
        p = rng.uniform([1, 1], [width - 1, height - 1])
        if all(np.hypot(*(p - q)) >= min_sep for q in pts):
            pts.append(p)
        tries += 1
    while len(pts) < n_stations:
        pts.append(rng.uniform([1, 1], [width - 1, height - 1]))
    pts = np.array(pts)
    drivers = rng.integers(10, 26, n_stations)
    stations = pd.DataFrame({
        "station_id": [f"ST{i+1:02d}" for i in range(n_stations)],
        "x_km": pts[:, 0].round(2), "y_km": pts[:, 1].round(2), "drivers": drivers})

    def days(n):
        mult = rng.lognormal(mean=-cv ** 2 / 2, sigma=cv, size=n)
        return np.vstack([rng.poisson(lam * daily_orders * m) for m in mult]).astype(float)

    return Instance(cell_xy=cell_xy, cell_area=cell_area, grid_shape=shape, stations=stations,
                    demand_train=days(train_days), demand_test=days(test_days), name=name)


def from_preset(key, train_days=20, test_days=10) -> Instance:
    return generate(**PRESETS[key], train_days=train_days, test_days=test_days, name=key)


def from_csv(stations: pd.DataFrame, orders: pd.DataFrame, grid=45, test_share=0.33) -> Instance:
    """
    stations.csv : station_id, x_km, y_km, drivers
    orders.csv   : day, x_km, y_km [, qty]
    Orders are binned to a grid; days split into train (fit zones) / test (validate).
    """
    req_s = {"station_id", "x_km", "y_km", "drivers"}
    req_o = {"day", "x_km", "y_km"}
    if not req_s.issubset(stations.columns):
        raise ValueError(f"stations.csv needs columns {sorted(req_s)}")
    if not req_o.issubset(orders.columns):
        raise ValueError(f"orders.csv needs columns {sorted(req_o)}")
    if (stations["drivers"] <= 0).any():
        raise ValueError("Every station needs at least 1 driver")
    if "qty" not in orders.columns:
        orders = orders.assign(qty=1)

    xmax = max(orders["x_km"].max(), stations["x_km"].max()) * 1.02
    ymax = max(orders["y_km"].max(), stations["y_km"].max()) * 1.02
    cell_xy, cell_area, (ny, nx) = _grid(xmax, ymax, grid)
    ix = np.clip((orders["x_km"] / xmax * nx).astype(int), 0, nx - 1)
    iy = np.clip((orders["y_km"] / ymax * ny).astype(int), 0, ny - 1)
    cell = iy * nx + ix
    day_ids = sorted(orders["day"].unique())
    D = np.zeros((len(day_ids), ny * nx))
    dmap = {d: i for i, d in enumerate(day_ids)}
    np.add.at(D, (orders["day"].map(dmap).to_numpy(), cell.to_numpy()), orders["qty"].to_numpy())
    n_test = max(1, int(round(len(day_ids) * test_share))) if len(day_ids) > 1 else 0
    train = D[: len(day_ids) - n_test] if n_test else D
    test = D[len(day_ids) - n_test:] if n_test else D
    return Instance(cell_xy=cell_xy, cell_area=cell_area, grid_shape=(ny, nx),
                    stations=stations.reset_index(drop=True), demand_train=train, demand_test=test,
                    name="Uploaded data")


def sample_csvs(inst: Instance, max_days=5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Export an instance as the CSV templates users can edit and re-upload."""
    rng = np.random.default_rng(0)
    rows = []
    for d in range(min(max_days, inst.demand_train.shape[0])):
        cnt = inst.demand_train[d].astype(int)
        idx = np.repeat(np.arange(inst.C), cnt)
        jitter = rng.uniform(-0.5, 0.5, (len(idx), 2)) * np.sqrt(inst.cell_area)
        xy = inst.cell_xy[idx] + jitter
        rows.append(pd.DataFrame({"day": d + 1, "x_km": xy[:, 0].round(3), "y_km": xy[:, 1].round(3)}))
    return inst.stations.copy(), pd.concat(rows, ignore_index=True)
