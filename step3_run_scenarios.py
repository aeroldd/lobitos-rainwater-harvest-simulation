# -*- coding: utf-8 -*-
"""
STEP 3 - run the engine on every Monte Carlo future and export the results.

Reads : csv/weather_plan_<scenario>.csv (step 2) and csv/historical_daily_simulation.csv (the real daily rain)
For each scenario, realisation, tank type and roof class it runs engine.run_unit on the 20 years of daily rain.
Writes: csv/economics_<scenario>.csv     Excel-ready, WIDE, cash saved only (no capex, no opex)
        csv/physical_<scenario>.csv      same rows, physical detail
        csv/fleet_yearly_<scenario>.csv  the whole programme (n_houses) per realisation and project year
        csv/summary_per_unit_<scenario>.csv, csv/scenario_comparison.csv
        csv/excel_20yr_plan_per_unit.csv expected-value plan + simple sampled plan, per unit, for the spreadsheet
        figures/fig3_*.png
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import economics_export as X
import engine as E
import figures as F
import step2_weather_mc as W2
from config import load_config
from roofs import load_roof_classes

STEP = 3
_G = {}


# =========================================================================================
# one realisation (runs in a worker process when workers > 1)
# =========================================================================================
def _init(arrays, year_index, params_list, ref_params, H):
    _G.update(arrays=arrays, year_index=year_index, params=params_list, ref=ref_params, H=H)


def _simulate_realisation(source_years):
    G = _G
    rain = np.concatenate([G["arrays"][G["year_index"][int(y)]] for y in source_years])
    w = E.prepare_weather(rain, G["ref"], E.initial_state(G["ref"]))
    starts = np.arange(0, G["H"] * 365, 365)
    out = {}
    for u, p in enumerate(G["params"]):
        arr, _ = E.run_unit(w, p, E.initial_state(p))
        agg = E.aggregate_years(arr, starts, p)
        for k, v in agg.items():
            out.setdefault(k, np.zeros((len(G["params"]), G["H"])))[u] = v
    return out


def simulate_scenario(cfg, plan, years, arrays, unit_params, workers):
    N, H = cfg.n_realisations, cfg.horizon_years
    src = plan.sort_values(["realisation", "project_year"]).source_rain_year.values.reshape(N, H)
    year_index = {int(y): i for i, y in enumerate(years)}
    ref = E.Params(**cfg.params)
    if workers > 1:
        with ProcessPoolExecutor(workers, initializer=_init, initargs=(arrays, year_index, unit_params, ref, H)) as ex:
            res = list(ex.map(_simulate_realisation, list(src), chunksize=max(1, N // (workers * 4))))
    else:
        _init(arrays, year_index, unit_params, ref, H)
        res = [_simulate_realisation(s) for s in src]
    keys = res[0].keys()
    return {k: np.stack([r[k] for r in res]) for k in keys}, src      # each (N, U, H)


# =========================================================================================
# run
# =========================================================================================
def run(cfg, run_dir, workers=None, log=print):
    workers = workers or cfg.workers
    run_dir = Path(run_dir)
    csv_dir = run_dir / "csv"
    daily_csv = csv_dir / "historical_daily_simulation.csv"
    years, arrays, is_en = W2.load_year_library(daily_csv)
    classes, roofs = load_roof_classes(cfg)
    N, H = cfg.n_realisations, cfg.horizon_years
    units = [(tt, rc) for tt in cfg.tank_types for _, rc in classes.iterrows()]
    unit_params = [E.make_params(cfg.params, rc.roof_area_m2, tt["tank_L"]) for tt, rc in units]
    U = len(units)
    mix = np.array([tt["share"] * rc.weight for tt, rc in units])
    mix = mix / mix.sum()
    en_set = set(cfg.el_nino_rain_years)
    log(f"[step 3] {len(cfg.scenarios)} scenarios x {N} realisations x {H} years x {U} units; {workers} worker(s)")
    results = {}
    for scen in cfg.scenarios:
        plan = pd.read_csv(csv_dir / f"weather_plan_{scen['key']}.csv")
        agg, src = simulate_scenario(cfg, plan, years, arrays, unit_params, workers)
        X.add_usd(agg, cfg.fx_pen_per_usd)
        # ---- long tables ----
        ids = {
            "scenario": np.full(N * U * H, scen["title"], dtype=object),
            "realisation": np.repeat(np.arange(1, N + 1), U * H),
            "project_year": np.tile(np.arange(1, H + 1), N * U),
            "rain_year_used": np.broadcast_to(src[:, None, :], (N, U, H)).ravel(),
            "el_nino_year": np.broadcast_to(plan.sort_values(["realisation", "project_year"]).el_nino_year.values.reshape(N, 1, H), (N, U, H)).ravel(),
            "tank_type": np.tile(np.repeat([tt["key"] for tt, _ in units], H), N),
            "tank_label": np.tile(np.repeat([tt["label"] for tt, _ in units], H), N),
            "roof_class": np.tile(np.repeat([rc.roof_class for _, rc in units], H), N),
            "roof_label": np.tile(np.repeat([rc.roof_label for _, rc in units], H), N),
            "roof_area_m2": np.tile(np.repeat([round(rc.roof_area_m2, 1) for _, rc in units], H), N)}
        flat = {k: v.reshape(-1) for k, v in agg.items()}
        df = X.build_rows(flat, ids)
        econ, phys = X.split_tables(df)
        X.round_for_csv(econ).to_csv(csv_dir / f"economics_{scen['key']}.csv", index=False)
        X.round_for_csv(phys).to_csv(csv_dir / f"physical_{scen['key']}.csv", index=False)
        # ---- fleet (all houses), mix of tank types and roof classes ----
        fleet = pd.DataFrame({"scenario": scen["title"], "realisation": np.repeat(np.arange(1, N + 1), H), "project_year": np.tile(np.arange(1, H + 1), N)})
        for k, name in (("savings_total_PEN_low", "fleet_savings_PEN_low"), ("savings_total_PEN_high", "fleet_savings_PEN_high"), ("savings_total_PEN_mid", "fleet_savings_PEN_mid"),
                        ("truck_deliveries_saved", "fleet_truck_deliveries_saved"), ("water_collected_L", "fleet_water_collected_L"),
                        ("water_used_from_system_L", "fleet_water_used_L"), ("water_spilled_L", "fleet_water_spilled_L"),
                        ("savings_total_USD_mid", "fleet_savings_USD_mid")):
            fleet[name] = (cfg.n_houses * (agg[k] * mix[None, :, None]).sum(1)).reshape(-1)
        X.round_for_csv(fleet).to_csv(csv_dir / f"fleet_yearly_{scen['key']}.csv", index=False)
        results[scen["key"]] = dict(agg=agg, src=src, flags=plan.sort_values(["realisation", "project_year"]).el_nino_year.values.reshape(N, H), fleet=fleet)
        log(f"[step 3]   done: {scen['short']}")

    tables = build_summaries(cfg, results, units, mix, csv_dir)
    build_excel_plan(cfg, run_dir, units)
    make_figures(cfg, run_dir, results, units, mix, years, arrays, tables)
    log(f"[step 3] wrote scenario CSVs, summaries and figures to {run_dir}")
    return results, tables


# =========================================================================================
# summaries
# =========================================================================================
def build_summaries(cfg, results, units, mix, csv_dir):
    N, H = cfg.n_realisations, cfg.horizon_years
    rows, fleet_rows = [], []
    for scen in cfg.scenarios:
        r = results[scen["key"]]
        a = r["agg"]
        per_scen = []
        for u, (tt, rc) in enumerate(units):
            cum_lo, cum_hi, cum_mid = (a[k][:, u, :].sum(1) for k in ("savings_total_PEN_low", "savings_total_PEN_high", "savings_total_PEN_mid"))
            row = dict(scenario=scen["title"], tank_label=tt["label"], roof_label=rc.roof_label, roof_area_m2=round(rc.roof_area_m2, 1),
                       mean_el_nino_years=r["flags"].sum(1).mean(),
                       annual_savings_PEN_low_mean=a["savings_total_PEN_low"][:, u, :].mean(), annual_savings_PEN_high_mean=a["savings_total_PEN_high"][:, u, :].mean(),
                       annual_savings_PEN_mid_mean=a["savings_total_PEN_mid"][:, u, :].mean(),
                       cum20_savings_PEN_mid_p10=np.percentile(cum_mid, 10), cum20_savings_PEN_mid_median=np.median(cum_mid), cum20_savings_PEN_mid_p90=np.percentile(cum_mid, 90),
                       cum20_savings_PEN_low_mean=cum_lo.mean(), cum20_savings_PEN_high_mean=cum_hi.mean(),
                       annual_water_collected_L=a["water_collected_L"][:, u, :].mean(), annual_water_used_L=a["water_used_from_system_L"][:, u, :].mean(),
                       annual_water_spilled_L=a["water_spilled_L"][:, u, :].mean(), annual_truck_deliveries_saved=a["truck_deliveries_saved"][:, u, :].mean(),
                       annual_shortage_days_avoided=a["days_short_avoided"][:, u, :].mean())
            rows.append(row); per_scen.append(row)
        pd.DataFrame(per_scen).round(2).to_csv(csv_dir / f"summary_per_unit_{scen['key']}.csv", index=False)
        fl = r["fleet"]
        cum = fl.groupby("realisation")[["fleet_savings_PEN_low", "fleet_savings_PEN_high", "fleet_savings_PEN_mid"]].sum()
        fleet_rows.append(dict(scenario=scen["title"], houses=cfg.n_houses, mean_el_nino_years=r["flags"].sum(1).mean(),
                               fleet_cum20_savings_PEN_mid_p10=np.percentile(cum.fleet_savings_PEN_mid, 10), fleet_cum20_savings_PEN_mid_median=np.median(cum.fleet_savings_PEN_mid),
                               fleet_cum20_savings_PEN_mid_p90=np.percentile(cum.fleet_savings_PEN_mid, 90), fleet_cum20_savings_PEN_mid_mean=cum.fleet_savings_PEN_mid.mean(),
                               fleet_cum20_savings_PEN_low_mean=cum.fleet_savings_PEN_low.mean(), fleet_cum20_savings_PEN_high_mean=cum.fleet_savings_PEN_high.mean()))
    unit_tbl, fleet_tbl = pd.DataFrame(rows), pd.DataFrame(fleet_rows)
    unit_tbl.round(2).to_csv(csv_dir / "scenario_comparison_per_unit.csv", index=False)
    fleet_tbl.round(0).to_csv(csv_dir / "scenario_comparison_fleet.csv", index=False)
    return dict(unit=unit_tbl, fleet=fleet_tbl)


def build_excel_plan(cfg, run_dir, units):
    """Simple 20-year plan per unit for the spreadsheet, from the REAL historical results:
       expected-value row (El Niño with the historical probability) and a sampled plan (El Niño only in chosen years)."""
    h = pd.read_csv(Path(run_dir) / "csv" / "economics_historical.csv")
    n_en = h[h.el_nino_year].rain_year_used.nunique()
    p = n_en / h.rain_year_used.nunique()
    keys = ["water_collected_L", "water_used_from_system_L", "water_spilled_L", "truck_deliveries_saved", "savings_trucks_PEN_low", "savings_trucks_PEN_high",
            "savings_heating_PEN_low", "savings_heating_PEN_high", "savings_total_PEN_low", "savings_total_PEN_high", "savings_total_PEN_mid"]
    rows = []
    for (tl, rl, ra), g in h.groupby(["tank_label", "roof_label", "roof_area_m2"]):
        en_m = g[g.el_nino_year][keys].mean()
        no_m = g[~g.el_nino_year][keys].mean()
        exp_m = p * en_m + (1 - p) * no_m
        for t in range(1, cfg.horizon_years + 1):
            wet = t in cfg.sample_plan_el_nino_years
            r = dict(tank_label=tl, roof_label=rl, roof_area_m2=ra, project_year=t, sample_plan_year_type="El Niño (wet)" if wet else "Normal",
                     probability_el_nino_used=round(p, 4))
            for k in keys:
                r[f"sample_plan_{k}"] = (en_m if wet else no_m)[k]
                r[f"expected_value_{k}"] = exp_m[k]
            rows.append(r)
    out = pd.DataFrame(rows)
    X.round_for_csv(out).to_csv(Path(run_dir) / "csv" / "excel_20yr_plan_per_unit.csv", index=False)


# =========================================================================================
# figures
# =========================================================================================
def _base_unit(cfg, units):
    mid = len(set(rc.roof_class for _, rc in units)) // 2
    return next(i for i, (tt, rc) in enumerate(units) if tt["key"] == cfg.tank_types[0]["key"] and rc.roof_class == f"R{mid + 1}")


def make_figures(cfg, run_dir, results, units, mix, years, arrays, tables):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    N, H = cfg.n_realisations, cfg.horizon_years
    scens = cfg.scenarios
    ub = _base_unit(cfg, units)
    tt_b, rc_b = units[ub]
    unit_txt = f"{tt_b['label']}, {rc_b.roof_area_m2:.0f} m² roof"
    tank_cols = {tt["key"]: c for tt, c in zip(cfg.tank_types, [F.BLUE, F.ORANGE, F.GREEN, F.PURPLE])}

    # 3.1 daily tank levels, one example 20-year future for two rules
    year_index = {int(y): i for i, y in enumerate(years)}
    p_unit = E.make_params(cfg.params, rc_b.roof_area_m2, tt_b["tank_L"])
    show = [scens[0], scens[1]] if len(scens) > 1 else [scens[0]]
    fig, axes = plt.subplots(len(show), 1, figsize=(11, 7.5), sharey=True, squeeze=False)
    for ax, s in zip(axes[:, 0], show):
        r = results[s["key"]]
        cand = [i for i in range(N) if r["flags"][i].sum() >= 2]
        i0 = cand[0] if cand else 0
        rain = np.concatenate([arrays[year_index[int(y)]] for y in r["src"][i0]])
        w = E.prepare_weather(rain, p_unit, E.initial_state(p_unit))
        arr, _ = E.run_unit(w, p_unit, E.initial_state(p_unit))
        x = np.arange(len(rain)) / 365.0 + 1
        ax.stackplot(x, arr["R"], arr["N"], colors=[F.BLUE, F.ORANGE], alpha=0.9, labels=["Rain tank", "Delivered (truck) tank"])
        for t in range(H):
            if r["flags"][i0][t]:
                ax.axvspan(t + 1, t + 2, color=F.RED, alpha=0.12)
        ax.set_xlim(1, H + 1); ax.set_ylim(0, cfg.params["ncap"] + tt_b["tank_L"] + 100); ax.set_ylabel("Water in tanks (L)")
        ax.set_xticks(np.arange(1, H + 1) + 0.5); ax.set_xticklabels([str(i) if i % 2 == 1 or H <= 10 else "" for i in range(1, H + 1)])
        ax.set_title(F.wrap(s["title"], 100) + f"   [example realisation {i0 + 1}]", fontsize=9)
        ax.grid(axis="y", ls="--", alpha=0.4)
    axes[-1, 0].set_xlabel("Project year (pink bands = El Niño years)")
    axes[0, 0].legend(loc="upper right", fontsize=8)
    F.finish(fig, run_dir, STEP, 1, f"One possible 20-year future: daily water in the tanks ({unit_txt})",
             "A single simulated future for two of the El Niño rules (each project year runs September to August). The rain tank (blue) matters mainly in the pink El Niño years, plus the occasional wetter normal year; otherwise the household relies on the delivered truck tank (orange).", "example_future_daily")

    # 3.2 cumulative savings per unit by scenario
    fig, ax = F.new_fig()
    w_ = 0.8 / len(cfg.tank_types)
    for j, tt in enumerate(cfg.tank_types):
        u = next(i for i, (t_, rc) in enumerate(units) if t_["key"] == tt["key"] and rc.roof_class == rc_b.roof_class)
        data = [results[s["key"]]["agg"]["savings_total_PEN_mid"][:, u, :].sum(1) for s in scens]
        pos = np.arange(len(scens)) + (j - (len(cfg.tank_types) - 1) / 2) * w_
        bp = ax.boxplot(data, positions=pos, widths=w_ * 0.9, whis=(5, 95), showfliers=False, patch_artist=True, showmeans=True)
        for patch in bp["boxes"]:
            patch.set_facecolor(tank_cols[tt["key"]]); patch.set_alpha(0.65)
        for pp, dd in zip(pos, data):
            ax.annotate(f"mean S/{np.mean(dd):,.0f}", (pp, np.percentile(dd, 95)), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=7.5)
    ax.set_xticks(range(len(scens))); ax.set_xticklabels([F.wrap(s["title"], 30) for s in scens], fontsize=7)
    ax.legend(handles=[Patch(color=tank_cols[tt["key"]], alpha=0.65, label=f"{tt['label']}, {rc_b.roof_area_m2:.0f} m² roof") for tt in cfg.tank_types], fontsize=8)
    ax.set(ylabel=f"Cash saved per unit over {H} years (S/, mid truck price)"); ax.grid(axis="y", ls="--", alpha=0.4)
    F.finish(fig, run_dir, STEP, 2, f"Total cash saved per unit over {H} years under each El Niño rule",
             "Cash saved = avoided truck orders + avoided LPG (capex and opex are NOT deducted; subtract them in Excel). Box = 25-75%, whiskers = 5-95%, triangle = mean. The wide boxes show how much one unit's lifetime saving depends on how many El Niños arrive.", "cum_savings_per_unit")

    # 3.3 savings vs number of El Niño years (base case)
    s0 = scens[0]
    r0 = results[s0["key"]]
    nEN = r0["flags"].sum(1)
    groups = sorted(set(np.minimum(nEN, 5)))
    fig, ax = F.new_fig()
    for j, tt in enumerate(cfg.tank_types):
        u = next(i for i, (t_, rc) in enumerate(units) if t_["key"] == tt["key"] and rc.roof_class == rc_b.roof_class)
        cum = r0["agg"]["savings_total_PEN_mid"][:, u, :].sum(1)
        data = [cum[np.minimum(nEN, 5) == g] for g in groups]
        pos = np.arange(len(groups)) + (j - (len(cfg.tank_types) - 1) / 2) * w_
        bp = ax.boxplot(data, positions=pos, widths=w_ * 0.9, whis=(5, 95), showfliers=False, patch_artist=True, showmeans=True)
        for patch in bp["boxes"]:
            patch.set_facecolor(tank_cols[tt["key"]]); patch.set_alpha(0.65)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([f"{g}" if g < 5 else "5 or more" for g in groups])
    ax.legend(handles=[Patch(color=tank_cols[tt["key"]], alpha=0.65, label=tt["label"]) for tt in cfg.tank_types], fontsize=8)
    ax.set(xlabel=f"Number of El Niño years in the {H}-year future", ylabel=f"Cash saved per unit over {H} years (S/, mid price)"); ax.grid(axis="y", ls="--", alpha=0.4)
    F.finish(fig, run_dir, STEP, 3, f"Lifetime savings depend on how many El Niño years occur. {F.wrap(s0['title'], 100)}".replace("\n", " "),
             f"Each box groups the realisations of the base case by their number of El Niño years ({unit_txt} for the first tank type; same roof for the others). Each extra El Niño year adds roughly the difference between a wet and a normal year's savings.", "savings_vs_n_el_nino")

    # 3.4 roof class effect
    fig, ax = F.new_fig()
    classes_ = sorted(set(rc.roof_class for _, rc in units))
    xs = np.arange(len(classes_))
    for j, tt in enumerate(cfg.tank_types):
        means, p10, p90, labs = [], [], [], []
        for c in classes_:
            u = next(i for i, (t_, rc) in enumerate(units) if t_["key"] == tt["key"] and rc.roof_class == c)
            ann = r0["agg"]["savings_total_PEN_mid"][:, u, :].mean(1)
            means.append(ann.mean()); p10.append(np.percentile(ann, 10)); p90.append(np.percentile(ann, 90)); labs.append(f"{units[u][1].roof_area_m2:.0f} m²")
        means, p10, p90 = map(np.array, (means, p10, p90))
        ax.bar(xs + (j - (len(cfg.tank_types) - 1) / 2) * w_, means, w_ * 0.9, color=tank_cols[tt["key"]], alpha=0.85, yerr=[means - p10, p90 - means], capsize=3, label=tt["label"])
    ax.set_xticks(xs); ax.set_xticklabels([f"{c}\n{next(rc.roof_label for _, rc in units if rc.roof_class == c)}" for c in classes_], fontsize=8)
    ax.set(ylabel="Average cash saved per unit per year (S/, mid price)"); ax.grid(axis="y", ls="--", alpha=0.4); ax.legend(fontsize=8)
    F.finish(fig, run_dir, STEP, 4, f"Average yearly savings by roof size class and tank type. {F.wrap(s0['title'], 100)}".replace("\n", " "),
             "Bars = mean over all realisations of the 20-year average annual saving; whiskers = 10th-90th percentile across realisations. Bigger roofs collect more water, with diminishing returns once the tank is the limit.", "savings_by_roof")

    # 3.5 where the water goes by scenario
    fig, axes = plt.subplots(1, len(cfg.tank_types), figsize=(11, 7.5), sharey=True, squeeze=False)
    for ax, tt in zip(axes[0], cfg.tank_types):
        u = next(i for i, (t_, rc) in enumerate(units) if t_["key"] == tt["key"] and rc.roof_class == rc_b.roof_class)
        used = np.array([results[s["key"]]["agg"]["water_used_from_system_L"][:, u, :].mean() for s in scens])
        spill = np.array([results[s["key"]]["agg"]["water_spilled_L"][:, u, :].mean() for s in scens])
        coll = np.array([results[s["key"]]["agg"]["water_collected_L"][:, u, :].mean() for s in scens])
        other = np.maximum(coll - used - spill, 0)
        x = np.arange(len(scens))
        ax.bar(x, used, color=F.BLUE, label="Used by household"); ax.bar(x, spill, bottom=used, color=F.ORANGE, label="Spilled"); ax.bar(x, other, bottom=used + spill, color="0.7", label="Moved to truck tank / stored")
        ax.set_xticks(x); ax.set_xticklabels([F.wrap(s["short"], 18) for s in scens], fontsize=7)
        ax.set_title(f"{tt['label']}, {rc_b.roof_area_m2:.0f} m² roof", fontsize=9.5); ax.grid(axis="y", ls="--", alpha=0.4)
    axes[0, 0].set_ylabel("Water collected per year (L, average)"); axes[0, 0].legend(fontsize=8)
    F.finish(fig, run_dir, STEP, 5, "Where the collected water goes, by El Niño rule and tank type (average year)",
             "A larger share of the collected water is spilled when El Niño years are more frequent, and the smaller 1,100 L retrofit tank spills more than the 3,800 L tank. This is the main physical limit on what a household can save.", "water_split")

    # 3.6 fleet totals
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 7.5), gridspec_kw=dict(width_ratios=[1.2, 1]))
    data = [results[s["key"]]["fleet"].groupby("realisation").fleet_savings_PEN_mid.sum().values / 1000 for s in scens]
    bp = ax1.boxplot(data, whis=(5, 95), showfliers=False, patch_artist=True, showmeans=True)
    for patch, c in zip(bp["boxes"], F.SCEN_COLOURS):
        patch.set_facecolor(c); patch.set_alpha(0.6)
    for i, d_ in enumerate(data, 1):
        ax1.annotate(f"mean {np.mean(d_):,.0f}k", (i, np.percentile(d_, 95)), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8)
    ax1.set_xticks(range(1, len(scens) + 1)); ax1.set_xticklabels([F.wrap(s["short"], 16) for s in scens], fontsize=7)
    ax1.set(ylabel=f"Cash saved by all {cfg.n_houses} houses over {H} years (thousand S/, mid price)"); ax1.grid(axis="y", ls="--", alpha=0.4)
    fl = r0["fleet"].pivot(index="realisation", columns="project_year", values="fleet_savings_PEN_mid") / 1000
    ax2.fill_between(fl.columns, fl.quantile(0.10), fl.quantile(0.90), color=F.BLUE, alpha=0.25, label="10th-90th percentile")
    ax2.plot(fl.columns, fl.mean(), color=F.BLUE, lw=2.5, label="Mean")
    ax2.plot(fl.columns, fl.median(), color="k", lw=1.5, ls="--", label="Median")
    ax2.set_title(F.wrap(s0["title"], 52), fontsize=8.5)
    ax2.set(xlabel="Project year", ylabel="Cash saved by all houses in the year (thousand S/)"); ax2.grid(ls="--", alpha=0.4); ax2.legend(fontsize=8)
    F.finish(fig, run_dir, STEP, 6, f"Programme-level savings for all {cfg.n_houses} houses (all installed from year 1, tank types and roof classes mixed)",
             "Left: lifetime cash saved by the whole programme under each rule. Right: yearly programme savings for the base case; the gap between mean and median shows how a few wet years carry the total. Build-out timing, capex and opex are handled in Excel.", "fleet")

    # 3.7 truck deliveries and shortage days
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 7.5))
    x = np.arange(len(scens))
    for j, tt in enumerate(cfg.tank_types):
        u = next(i for i, (t_, rc) in enumerate(units) if t_["key"] == tt["key"] and rc.roof_class == rc_b.roof_class)
        tr = [results[s["key"]]["agg"]["truck_deliveries_saved"][:, u, :].mean() for s in scens]
        sd = [results[s["key"]]["agg"]["days_short_avoided"][:, u, :].mean() for s in scens]
        off = (j - (len(cfg.tank_types) - 1) / 2) * w_
        ax1.bar(x + off, tr, w_ * 0.9, color=tank_cols[tt["key"]], label=tt["label"]); ax2.bar(x + off, sd, w_ * 0.9, color=tank_cols[tt["key"]], label=tt["label"])
    for ax, yl in ((ax1, "Truck deliveries saved per year (1,100 L orders)"), (ax2, "Water-shortage days avoided per year")):
        ax.set_xticks(x); ax.set_xticklabels([F.wrap(s["short"], 16) for s in scens], fontsize=7); ax.set_ylabel(yl); ax.grid(axis="y", ls="--", alpha=0.4)
    ax1.legend(fontsize=8)
    F.finish(fig, run_dir, STEP, 7, f"Truck deliveries saved and shortage days avoided per unit ({rc_b.roof_area_m2:.0f} m² roof)",
             "Left: average extra truck orders avoided each year (the source of the cash saved on trucks). Right: days with more than half of demand unmet that the system avoids; this water-security benefit is not valued in the cash savings.", "trucks_and_shortage")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="outputs/step1_test")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--n-realisations", type=int, default=None)
    a = ap.parse_args()
    c = load_config(a.config)
    if a.n_realisations:
        c.n_realisations = a.n_realisations
    run(c, a.out, a.workers)
