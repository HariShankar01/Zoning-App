"""
Delivery Zone Redesign — Decision Support Prototype
Run:  streamlit run app.py
Based on Carlsson et al. (2025), INFORMS J. Applied Analytics 55(5):412-423 (Ninja Van).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import data as D
import model as M

st.set_page_config(page_title="Delivery Zone Redesign — DSS", page_icon="🚚", layout="wide")

PAPER_URL = "https://pubsonline.informs.org/doi/10.1287/inte.2025.0247"
PALETTE = px.colors.qualitative.Light24 + px.colors.qualitative.Dark24

# ==============================================================================================
# Sidebar — inputs
# ==============================================================================================
st.sidebar.title("🚚 Zone Redesign DSS")
st.sidebar.caption("Min-max work-span zoning · weighted Voronoi · subgradient")

src = st.sidebar.radio("Data source", ["Sample test city", "Upload CSV"], horizontal=True)
train_days = st.sidebar.slider("Training days (fit zones)", 5, 40, 20)
test_days = st.sidebar.slider("Test days (validate)", 3, 20, 10)

inst = None
if src == "Sample test city":
    preset = st.sidebar.selectbox("Scenario", list(D.PRESETS))
    inst = D.from_preset(preset, train_days, test_days)
else:
    f_st = st.sidebar.file_uploader("stations.csv", type="csv")
    f_or = st.sidebar.file_uploader("orders.csv", type="csv")
    grid = st.sidebar.slider("Grid resolution (cells per side)", 20, 70, 45)
    if f_st and f_or:
        try:
            inst = D.from_csv(pd.read_csv(f_st), pd.read_csv(f_or), grid=grid)
        except Exception as e:  # noqa: BLE001
            st.sidebar.error(f"Upload error: {e}")
    if inst is None:
        st.sidebar.info("Upload both files (templates in the Input Data tab). Showing Test City A meanwhile.")
        inst = D.from_preset(list(D.PRESETS)[0], train_days, test_days)

with st.sidebar.expander("⚙️ Operations parameters", expanded=False):
    ops = M.OpsParams(
        speed_kmph=st.number_input("Avg speed (km/h)", 5.0, 60.0, 22.0, 1.0),
        circuity=st.number_input("Road circuity factor", 1.0, 2.0, 1.25, 0.05),
        service_min=st.number_input("Service time / order (min)", 1.0, 20.0, 5.0, 0.5),
        bhh_beta=st.number_input("BHH constant β", 0.5, 1.5, 0.92, 0.01),
        van_capacity=int(st.number_input("Vehicle capacity (orders/trip)", 10, 300, 60, 5)),
        sort_fixed_min=st.number_input("Sorting fixed time (min)", 0.0, 240.0, 45.0, 5.0),
        sort_per_order_min=st.number_input("Sorting time / order (min)", 0.0, 1.0, 0.06, 0.01),
    )

with st.sidebar.expander("🧮 Optimisation settings", expanded=True):
    method = st.radio("Demand uncertainty", ["SAA", "Robust"], horizontal=True,
                      help="SAA = minimise average-day work span. Robust = minimise worst sampled day.")
    opt = M.OptParams(
        method=method,
        iterations=st.slider("Max iterations", 5, 200, 60),
        step_km=st.slider("Initial step size (km)", 0.1, 5.0, 1.5, 0.1),
    )
    base_kind = st.radio("Current zoning (baseline)", ["legacy", "nearest"], horizontal=True,
                         help="legacy = manually drawn zones (distorted); nearest = plain nearest-station Voronoi")

with st.sidebar.expander("💰 Business settings", expanded=False):
    cost_hr = st.number_input("Driver cost (USD / hour)", 0.5, 50.0, 4.0, 0.5)
    min_orders = st.number_input("Mgmt rule: min avg orders / station", 0, 5000, 150, 10)
    max_ws_target = st.number_input("Mgmt rule: max work span target (min)", 60, 1200, 480, 10)

st.sidebar.markdown(f"📄 [Source paper]({PAPER_URL})")

# ==============================================================================================
# Tabs
# ==============================================================================================
t_prob, t_in, t_zone, t_res, t_test, t_model = st.tabs(
    ["📘 Problem", "📥 Input data", "🗺️ Zones", "📊 Results & KPIs", "🧪 Test cases", "📐 Model logic"])

# ---------------------------------------------------------------- Input data (first: allows edits)
with t_in:
    st.subheader(f"Input data — {inst.name}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Stations", inst.K)
    c2.metric("Drivers", int(inst.stations["drivers"].sum()))
    c3.metric("Grid cells", f"{inst.C:,}")
    c4.metric("Avg orders / day", f"{inst.demand_train.sum(1).mean():,.0f}")

    st.markdown("**Stations (fixed network)** — edit driver counts to run what-if scenarios")
    edited = st.data_editor(inst.stations, key=f"ed_{inst.name}", hide_index=True,
                            disabled=["station_id", "x_km", "y_km"],
                            column_config={"drivers": st.column_config.NumberColumn(min_value=1, max_value=200, step=1)})
    inst.stations = edited.assign(drivers=edited["drivers"].clip(lower=1).astype(int))

    avg_dem = inst.demand_train.mean(0).reshape(inst.grid_shape)
    ny, nx = inst.grid_shape
    xs = inst.cell_xy[:nx, 0]
    ys = inst.cell_xy[::nx, 1]
    cA, cB = st.columns([3, 2])
    with cA:
        fig = go.Figure(go.Heatmap(z=avg_dem, x=xs, y=ys, colorscale="YlOrRd",
                                   colorbar=dict(title="orders/day")))
        fig.add_trace(go.Scatter(x=inst.stations.x_km, y=inst.stations.y_km, mode="markers+text",
                                 text=inst.stations.station_id, textposition="top center",
                                 marker=dict(symbol="star", size=14, color="black"), name="Stations"))
        fig.update_layout(title="Average daily demand density", height=480, xaxis_title="km",
                          yaxis_title="km", yaxis_scaleanchor="x", margin=dict(t=40, b=10))
        st.plotly_chart(fig)
    with cB:
        daily = pd.DataFrame({"day": range(1, inst.demand_train.shape[0] + inst.demand_test.shape[0] + 1),
                              "orders": np.r_[inst.demand_train.sum(1), inst.demand_test.sum(1)],
                              "set": ["train"] * inst.demand_train.shape[0] + ["test"] * inst.demand_test.shape[0]})
        st.plotly_chart(px.bar(daily, x="day", y="orders", color="set", title="Daily order volume (scenarios)",
                               height=480))

    st.markdown("**CSV templates** — download, replace with your own data, upload via sidebar")
    s_csv, o_csv = D.sample_csvs(inst)
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ stations.csv", s_csv.to_csv(index=False).encode(), "stations.csv", "text/csv")
    d2.download_button("⬇️ orders.csv (5 days)", o_csv.to_csv(index=False).encode(), "orders.csv", "text/csv")

# ---------------------------------------------------------------- Solve
base = M.baseline(inst, ops, base_kind)
res = M.optimise(inst, ops, opt)
tb_base = M.station_table(base, inst.demand_test, inst, ops)
tb_opt = M.station_table(res, inst.demand_test, inst, ops)
k_base = M.kpis(tb_base, cost_hr)
k_opt = M.kpis(tb_opt, cost_hr)


def zone_map(assign, tbl, title):
    K = inst.K
    z = assign.reshape(inst.grid_shape)
    cols = [PALETTE[i % len(PALETTE)] for i in range(K)]
    scale = []
    for i, c in enumerate(cols):
        scale += [[i / K, c], [(i + 1) / K, c]]
    hover = np.array([f"{tbl.station_id[k]} · {tbl.avg_workspan_min[k]:.0f} min" for k in range(K)])[z]
    fig = go.Figure(go.Heatmap(z=z, x=xs, y=ys, colorscale=scale, zmin=-0.5, zmax=K - 0.5,
                               showscale=False, opacity=0.8, text=hover, hoverinfo="text"))
    lab = [f"{r.station_id}<br>{r.avg_workspan_min:.0f}m" for r in tbl.itertuples()]
    fig.add_trace(go.Scatter(x=inst.stations.x_km, y=inst.stations.y_km, mode="markers+text", text=lab,
                             textposition="top center", textfont=dict(size=10, color="black"),
                             marker=dict(symbol="star", size=13, color="black"), showlegend=False))
    fig.update_layout(title=title, height=520, xaxis_title="km", yaxis_title="km",
                      yaxis_scaleanchor="x", margin=dict(t=40, b=10))
    return fig


# ---------------------------------------------------------------- Problem
with t_prob:
    st.title("Redesigning Delivery Zones for Equitable & Efficient Last-Mile Delivery")
    st.caption("Prototype decision-support system · based on Carlsson, Lim, Liu, Yu, Arntong & Tan (2025), "
               "*INFORMS Journal on Applied Analytics* 55(5):412–423 — Ninja Van, Southeast Asia")
    a, b = st.columns([3, 2])
    with a:
        st.markdown("""
**Business problem.** A last-mile carrier divides each city into *zones*; every customer address belongs to one
delivery station, whose drivers serve it. Zones at Ninja Van were drawn by heuristics and patched by hand,
so workloads drifted apart: in the test city some stations averaged 10+ hours of driver delivery time while
others averaged ~5, and some work spans exceeded 20 hours.

**Decision.** Redraw zone boundaries (stations and driver headcount stay fixed) so that the
**most overloaded station's work span is as small as possible** — fairer for drivers, and the network
finishes earlier.

**Who uses this tool.**
- *Network planning manager* — loads demand, compares current vs proposed zones, approves.
- *Station heads* — see their new boundary, order volume and expected work span.
- *Analysts / testers* — run the test suite and scenario comparisons.
""")
    with b:
        st.markdown("**Paper's reported impact (field pilot, 17 treatment stations)**")
        st.dataframe(pd.DataFrame({
            "Metric": ["Max avg work span (simulation)", "Driver delivery time (simulation)",
                       "Avg station work span (pilot)", "Driver delivery time (pilot)",
                       "Std dev of station work span (pilot)", "Annual saving — nationwide (est.)"],
            "Change": ["−20%", "−17%", "−6.6% (−38.9 min)", "−3.5% (−15.2 min)", "−6.7%", "≈ US$440k"]}),
            hide_index=True)
    st.markdown("**Decision flow**")
    st.graphviz_chart("""
digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#EEF3FB", fontname="Helvetica"];
 A [label="Historical orders\\n(by day, location)"]; B [label="Stations &\\ndriver counts"];
 C [label="Ops parameters\\n(speed, service, sorting)"];
 D [label="Build demand\\nscenarios (train/test)"]; E [label="Weighted Voronoi\\nzones R(w)"];
 F [label="Estimate work span\\nper station (BHH / VRP)"]; G [label="Subgradient update\\nw_k ↑ if overloaded"];
 H [label="Converged?", shape=diamond, fillcolor="#FFF4D6"]; I [label="Validate on test days\\n+ mgmt rules"];
 J [label="Manager review\\n& rollout", fillcolor="#E3F5E1"];
 A->D; B->E; C->F; D->F; E->F; F->G; G->H; H->E [label="no"]; H->I [label="yes"]; I->J; }
""")

# ---------------------------------------------------------------- Zones
with t_zone:
    st.subheader("Current vs optimised zones")
    st.caption("Colours = station zones · stars = depots · labels = avg work span on test days")
    z1, z2 = st.columns(2)
    z1.plotly_chart(zone_map(base.assign, tb_base, f"Current zoning ({base_kind})"))
    z2.plotly_chart(zone_map(res.assign, tb_opt, f"Optimised zoning ({opt.method})"))
    moved = (base.assign != res.assign).mean()
    st.info(f"**{moved:.0%} of cells change station.** In practice management would then adjust boundaries to "
            "follow main roads and rivers before rollout (as Ninja Van did).")
    out = pd.DataFrame({"cell_id": np.arange(inst.C), "x_km": inst.cell_xy[:, 0].round(3),
                        "y_km": inst.cell_xy[:, 1].round(3),
                        "current_station": inst.stations.station_id.to_numpy()[base.assign],
                        "new_station": inst.stations.station_id.to_numpy()[res.assign]})
    st.download_button("⬇️ Download new zone assignment (CSV)", out.to_csv(index=False).encode(),
                       "zone_assignment.csv", "text/csv")

# ---------------------------------------------------------------- Results
with t_res:
    st.subheader("Results — evaluated out-of-sample on test days")

    def delta(key, fmt="{:.1f}"):
        b_, o_ = k_base[key], k_opt[key]
        return fmt.format(o_), f"{(o_ - b_) / b_:+.1%}" if b_ else None

    m = st.columns(4)
    for col, key in zip(m, ["Max avg work span (min)", "Std dev work span (min)",
                            "Worst-day work span (min)", "Avg driver delivery time (min)"]):
        v, d_ = delta(key)
        col.metric(key, v, d_, delta_color="inverse")
    m2 = st.columns(4)
    v, d_ = delta("Total driver hours / day")
    m2[0].metric("Total driver hours / day", v, d_, delta_color="inverse")
    saving = k_base["Driver cost / month"] - k_opt["Driver cost / month"]
    m2[1].metric("Driver cost change / month (USD)", f"{-saving:+,.0f}", delta_color="off")
    m2[2].metric("Iterations run", f"{len(res.history)} ({'converged' if res.converged_at is not None else 'hit max'})")
    over = (tb_opt["avg_workspan_min"] > max_ws_target).sum()
    m2[3].metric("Stations over work-span target", int(over), int(over - (tb_base["avg_workspan_min"] > max_ws_target).sum()),
                 delta_color="inverse")

    if k_opt["Total driver hours / day"] > k_base["Total driver hours / day"]:
        st.warning("Trade-off: the min-max objective lowers the worst station's load, but total driver hours can rise "
                   "slightly because some customers now go to a farther depot. Present this to management as the "
                   "price of equity.")

    cmp = pd.DataFrame({"station": inst.stations.station_id,
                        "Current": tb_base.avg_workspan_min, "Optimised": tb_opt.avg_workspan_min})
    cmp_l = cmp.melt("station", var_name="zoning", value_name="work span (min)")
    fig = px.bar(cmp_l, x="station", y="work span (min)", color="zoning", barmode="group",
                 title="Average work span per station", color_discrete_sequence=["#B0B7C3", "#2E6FDB"])
    fig.add_hline(y=max_ws_target, line_dash="dot", annotation_text="target")
    st.plotly_chart(fig)

    r1, r2 = st.columns(2)
    with r1:
        h = res.history
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=h.iteration, y=h.max_workspan, name="max work span"))
        fig.add_trace(go.Scatter(x=h.iteration, y=h.mean_workspan, name="mean work span"))
        fig.update_layout(title="Algorithm convergence (training days)", xaxis_title="iteration",
                          yaxis_title="minutes", height=380)
        st.plotly_chart(fig)
    with r2:
        dist = M.distance_matrix(inst, ops)
        wb = M.compute_workspan(base.assign, inst.demand_test, dist, inst, ops)["workspan"]
        wo = M.compute_workspan(res.assign, inst.demand_test, dist, inst, ops)["workspan"]
        box = pd.concat([pd.DataFrame({"work span (min)": wb.ravel(), "zoning": "Current"}),
                         pd.DataFrame({"work span (min)": wo.ravel(), "zoning": "Optimised"})])
        st.plotly_chart(px.box(box, x="zoning", y="work span (min)", color="zoning", height=380,
                               title="Station-day work span distribution (test days)",
                               color_discrete_sequence=["#B0B7C3", "#2E6FDB"]))

    st.markdown("**Station-level output**")
    show = tb_opt.copy()
    show["Δ work span (min)"] = (tb_opt.avg_workspan_min - tb_base.avg_workspan_min).round(1)
    show["mgmt: min orders"] = np.where(show.avg_orders_day >= min_orders, "✅", "⚠️ below")
    st.dataframe(show, hide_index=True)

# ---------------------------------------------------------------- Tests
with t_test:
    st.subheader("Automated test cases (run live on current inputs)")
    dist = M.distance_matrix(inst, ops)
    rows = []

    def add(tid, name, inp, expected, actual, ok, warn_only=False):
        rows.append({"ID": tid, "Test": name, "Input": inp, "Expected": expected, "Actual": actual,
                     "Status": "✅ PASS" if ok else ("⚠️ WARN" if warn_only else "❌ FAIL")})

    cnt = np.bincount(res.assign, minlength=inst.K)
    add("TC01", "Coverage", "optimised zones", f"all {inst.C} cells assigned",
        f"{len(res.assign)} assigned", len(res.assign) == inst.C and res.assign.min() >= 0)
    add("TC02", "Non-overlap", "optimised zones", "Σ zone cells = total cells",
        f"{cnt.sum()} = {inst.C}", cnt.sum() == inst.C)
    comps = M.zone_components(res.assign, inst.grid_shape, inst.K)
    add("TC03", "Contiguity", "optimised zones", "each zone = 1 connected piece",
        f"max pieces = {comps.max()}", (comps[cnt > 0] == 1).all())
    own = M.depot_in_own_zone(res, inst)
    add("TC04", "Depot inside own zone", "optimised zones", "all non-empty zones",
        f"{own[cnt > 0].sum()}/{(cnt > 0).sum()}", own[cnt > 0].all())
    add("TC05", "Equity: max work span ↓", "test days", "optimised ≤ current",
        f"{k_opt['Max avg work span (min)']:.0f} vs {k_base['Max avg work span (min)']:.0f}",
        k_opt["Max avg work span (min)"] <= k_base["Max avg work span (min)"] + 1e-6)
    add("TC06", "Dispersion ↓", "test days", "std optimised ≤ current",
        f"{k_opt['Std dev work span (min)']:.1f} vs {k_base['Std dev work span (min)']:.1f}",
        k_opt["Std dev work span (min)"] <= k_base["Std dev work span (min)"] + 1e-6)
    add("TC07", "Zero weights = nearest station", "w = 0", "AWVD = argmin distance", "compared all cells",
        (M.awvd_assign(dist, np.zeros(inst.K)) == dist.argmin(1)).all())
    o = M.compute_workspan(res.assign, inst.demand_test, dist, inst, ops)["orders"]
    add("TC08", "Demand conservation", "test days", "Σ station orders = Σ demand",
        f"{o.sum():,.0f} = {inst.demand_test.sum():,.0f}", np.isclose(o.sum(), inst.demand_test.sum()))
    # single-station edge case
    one = M.Instance(inst.cell_xy, inst.cell_area, inst.grid_shape, inst.stations.iloc[[0]].reset_index(drop=True),
                     inst.demand_train[:3], inst.demand_test[:2], "one")
    r1_ = M.optimise(one, ops, M.OptParams(iterations=5))
    add("TC09", "Edge: single station", "K = 1", "whole region → ST01", f"{(r1_.assign == 0).mean():.0%} cells",
        (r1_.assign == 0).all())
    # zero demand edge case
    zero = M.compute_workspan(res.assign, np.zeros((1, inst.C)), dist, inst, ops)["workspan"]
    add("TC10", "Edge: zero demand", "all demand = 0", f"work span = sorting fixed ({ops.sort_fixed_min:.0f})",
        f"{np.unique(zero.round(3))}", np.allclose(zero, ops.sort_fixed_min) and not np.isnan(zero).any())
    # more drivers -> lower driver time
    kmax = int(tb_opt.avg_workspan_min.idxmax())
    more = inst.stations.copy()
    more.loc[kmax, "drivers"] += 5
    inst2 = M.Instance(inst.cell_xy, inst.cell_area, inst.grid_shape, more, inst.demand_train, inst.demand_test)
    ws2 = M.compute_workspan(res.assign, inst.demand_test, dist, inst2, ops)["workspan"].mean(0)[kmax]
    add("TC11", "Monotonic: +5 drivers ↓ work span", f"{inst.stations.station_id[kmax]} (+5)", "lower work span",
        f"{tb_opt.avg_workspan_min[kmax]:.0f} → {ws2:.0f}", ws2 < tb_opt.avg_workspan_min[kmax])
    # robust vs SAA
    rS = M.optimise(inst, ops, M.OptParams("SAA", opt.iterations, opt.step_km))
    rR = M.optimise(inst, ops, M.OptParams("Robust", opt.iterations, opt.step_km))
    wS = M.compute_workspan(rS.assign, inst.demand_train, dist, inst, ops)["workspan"].max()
    wR = M.compute_workspan(rR.assign, inst.demand_train, dist, inst, ops)["workspan"].max()
    add("TC12", "Robust protects worst day", "train days", "robust worst-day ≤ SAA worst-day",
        f"{wR:.0f} vs {wS:.0f}", wR <= wS + 1, warn_only=True)
    lo = tb_opt[tb_opt.avg_orders_day < min_orders].station_id.tolist()
    add("TC13", "Mgmt rule: min orders/station", f"≥ {min_orders}", "all stations", "ok" if not lo else ", ".join(lo),
        not lo, warn_only=True)
    add("TC14", "Mgmt rule: work span target", f"≤ {max_ws_target} min", "all stations",
        f"{over} station(s) over", over == 0, warn_only=True)

    tdf = pd.DataFrame(rows)
    n_pass = tdf.Status.str.contains("PASS").sum()
    st.metric("Passed", f"{n_pass}/{len(tdf)}")
    st.dataframe(tdf, hide_index=True)
    st.download_button("⬇️ Test report (CSV)", tdf.to_csv(index=False).encode(), "test_report.csv", "text/csv")

    st.markdown("---\n**Scenario comparison** — all sample cities × both uncertainty methods (default parameters)")
    if st.button("▶ Run scenario comparison"):
        rec = []
        for key in D.PRESETS:
            ii = D.from_preset(key, train_days, test_days)
            bb = M.station_table(M.baseline(ii, ops, base_kind), ii.demand_test, ii, ops)
            kb_ = M.kpis(bb, cost_hr)
            for meth in ["SAA", "Robust"]:
                rr = M.optimise(ii, ops, M.OptParams(meth, opt.iterations, opt.step_km))
                ko_ = M.kpis(M.station_table(rr, ii.demand_test, ii, ops), cost_hr)
                rec.append({"Scenario": key.split("—")[0].strip(), "Method": meth,
                            "Max WS current": round(kb_["Max avg work span (min)"]),
                            "Max WS optimised": round(ko_["Max avg work span (min)"]),
                            "Δ max WS": f"{ko_['Max avg work span (min)'] / kb_['Max avg work span (min)'] - 1:+.1%}",
                            "Δ std": f"{ko_['Std dev work span (min)'] / kb_['Std dev work span (min)'] - 1:+.1%}",
                            "Δ driver hrs": f"{ko_['Total driver hours / day'] / kb_['Total driver hours / day'] - 1:+.1%}"})
        st.dataframe(pd.DataFrame(rec), hide_index=True)

# ---------------------------------------------------------------- Model
with t_model:
    st.subheader("Model logic (technical design)")
    st.markdown("**Sets & parameters**")
    st.dataframe(pd.DataFrame([
        ["k ∈ {1..K}", "Delivery stations (fixed locations p_k)", "stations.csv"],
        ["x ∈ cells", "Customer locations, discretised to a grid", "orders.csv → grid"],
        ["n ∈ {1..N}", "Demand scenarios (historical days)", "orders.csv day"],
        ["d_x^n", "Orders at cell x on day n", "orders.csv"],
        ["D_k", "Drivers at station k", "stations.csv"],
        ["dist(x,k)", "Rectilinear distance × circuity", "computed"],
        ["v, s, Q, β", "Speed, service time, vehicle capacity, BHH constant", "sidebar"],
        ["a, b", "Sorting time = a + b · orders (regression)", "sidebar"],
    ], columns=["Symbol", "Meaning", "Source"]), hide_index=True)

    st.markdown("**Decision variables:** zones $R_1,\\dots,R_K$ — represented through weights $w_k$ of an "
                "additively weighted Voronoi diagram.")
    st.markdown("**Primal problem (paper, Appendix A)**")
    st.latex(r"\min_{R_1,\dots,R_K}\ \max_{k}\ \frac{1}{N}\sum_{n=1}^{N}\mathrm{Workspan}(\mathbf d^n,p_k,R_k)"
             r"\quad\text{(SAA; Robust uses }\max_n\text{)}")
    st.latex(r"\text{s.t.}\quad \textstyle\bigcup_k R_k=\text{service region},\qquad R_k\cap R_{k'}=\varnothing\ \ \forall k\neq k'")
    st.markdown("**Zone shape (AWVD)** — guarantees coverage, non-overlap and contiguity by construction")
    st.latex(r"R_k(w)=\{x:\ \mathrm{dist}(x,p_k)+w_k\le \mathrm{dist}(x,p_j)+w_j\ \ \forall j\}")
    st.markdown("**Work span estimate (prototype uses BHH continuous approximation; paper solves VRPs)**")
    st.latex(r"n_k=\sum_{x\in R_k}d_x,\quad m_k=\frac{n_k}{D_k},\quad "
             r"L_k=\beta\sqrt{\tfrac{|R_k|}{D_k}\,m_k}+2\left\lceil \tfrac{m_k}{Q}\right\rceil \bar r_k")
    st.latex(r"\mathrm{Workspan}_k=\underbrace{a+b\,n_k}_{\text{sorting}}+\underbrace{\frac{L_k}{v}+s\,m_k}_{\text{driver delivery}}")
    st.markdown("**Dual subgradient update** (paper: $G_k=-\\tfrac1K\\iint_{R_k(w)}f$)")
    st.latex(r"w_k^{t+1}=w_k^{t}+\frac{\alpha_0}{\sqrt{t+1}}\cdot\frac{W_k-\overline W}{\overline W}"
             r"\quad\Rightarrow\ \text{overloaded zones shrink, underloaded zones grow}")
    st.markdown("**Pseudocode**")
    st.code("""INPUT  stations p_k, drivers D_k, demand days d^1..d^N, params, method ∈ {SAA, Robust}
w ← 0 ;  best ← ∞
FOR t = 0 .. T-1:
    R  ← AWVD(w)                         # each cell → argmin_k dist(x,p_k) + w_k
    FOR each station k, day n:  W_kn ← Workspan(d^n, p_k, R_k)
    W_k ← mean_n W_kn  (SAA)   |   max_n W_kn  (Robust)
    IF max_k W_k < best:  best ← max_k W_k ; w* ← w
    IF (max W − min W)/mean W < tol:  STOP
    g_k ← (W_k − mean W) / mean W
    w   ← w + α0/√(t+1) · g ;  w ← w − mean(w)
OUTPUT zones R(w*), station KPIs on hold-out test days
""", language="text")
    st.markdown("""
**Assumptions & limits of the prototype**
- Work span uses the BHH approximation, not a VRP solve per iteration. Production version: plug in a VRP solver (e.g. OR-Tools) inside `compute_workspan`.
- Roads, rivers and other physical barriers are not modelled (rectilinear × circuity). Management adjusts boundaries afterwards.
- Drivers are split evenly within a station's zone; there is no explicit van/bike fleet mix.
- Weights are recentred each iteration; the best-found solution, not the last one, is returned.
""")
