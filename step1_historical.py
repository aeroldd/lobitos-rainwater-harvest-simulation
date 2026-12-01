# -*- coding: utf-8 -*-
"""
STEP 1 - simulate every real year (1981-2025 record), save results and make the historical figures.

Reads : the daily rain CSV (config.rain_csv)
Writes (run folder):
  csv/historical_daily_simulation.csv    day-by-day tank results for one baseline unit (first tank type, median roof)
  csv/economics_historical.csv           Excel-ready: money saved per unit per real rain-year (all tank types x roof classes)
  csv/physical_historical.csv            same rows with the physical detail
  csv/historical_summary_by_year_type.csv  El Niño vs normal averages per unit
  csv/roof_classes.csv, csv/data_dictionary.csv
  figures/fig1_*.png
Run alone:  python step1_historical.py --out outputs/test
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import engine as E
import economics_export as X
import figures as F
from config import load_config
from roofs import load_roof_classes

STEP = 1


def run(cfg, run_dir, log=print):
    run_dir = Path(run_dir)
    (run_dir / "csv").mkdir(parents=True, exist_ok=True)
    s = E.load_rain_csv(cfg.rain_csv)
    ry = E.rain_year_of(s.index)
    starts = E.year_starts(ry)
    en_set = set(cfg.el_nino_rain_years)
    classes, roofs = load_roof_classes(cfg)
    classes.to_csv(run_dir / "csv" / "roof_classes.csv", index=False)
    X.write_data_dictionary(run_dir / "csv" / "data_dictionary.csv")
    base_roof = float(np.median(roofs)) if roofs is not None else float(cfg.roof_default_m2)
    log(f"[step 1] {len(s)} days of rain ({s.index[0].date()} to {s.index[-1].date()}); {len(classes)} roof class(es); baseline roof {base_roof:.0f} m²")

    p0 = E.make_params(cfg.params, base_roof, cfg.tank_types[0]["tank_L"])
    weather = E.prepare_weather(s.values, p0, E.initial_state(p0))   # same rain -> same roads / deliveries for every unit

    rows, daily_base = [], None
    for tt in cfg.tank_types:
        for _, rc in classes.iterrows():
            p = E.make_params(cfg.params, rc.roof_area_m2, tt["tank_L"])
            arr, _ = E.run_unit(weather, p, E.initial_state(p))
            agg = X.add_usd(E.aggregate_years(arr, starts, p), cfg.fx_pen_per_usd)
            ids = dict(scenario="Historical record", realisation=0, project_year="", rain_year_used=ry[starts],
                       el_nino_year=np.array([y in en_set for y in ry[starts]]),
                       tank_type=tt["key"], tank_label=tt["label"], roof_class=rc.roof_class, roof_label=rc.roof_label,
                       roof_area_m2=round(rc.roof_area_m2, 1))
            df = X.build_rows(agg, ids)
            rows.append(df[df.days_in_year >= 360])
    allrows = pd.concat(rows, ignore_index=True)
    econ, phys = X.split_tables(allrows)
    X.round_for_csv(econ).to_csv(run_dir / "csv" / "economics_historical.csv", index=False)
    X.round_for_csv(phys).to_csv(run_dir / "csv" / "physical_historical.csv", index=False)

    # ---- baseline unit: daily CSV ----
    pb = E.make_params(cfg.params, base_roof, cfg.tank_types[0]["tank_L"])
    arr, _ = E.run_unit(weather, pb, E.initial_state(pb))
    complete = pd.Series(ry).map(pd.Series(ry).value_counts()).values >= 360
    daily = pd.DataFrame({
        "date": s.index, "rain_year": ry, "complete_rain_year": complete,
        "el_nino_year": [y in en_set for y in ry], "rain_mm": s.values,
        "road_blocked": arr["blocked"], "day_mode": pd.Series(arr["mode"]).map({E.CONS: "conservation", E.SUPP: "rain tank supplementing", E.IDLE: "rain tank not used"}).values,
        "rain_tank_L": arr["R"], "delivered_tank_L": arr["N"], "delivered_tank_without_system_L": arr["N0"],
        "water_collected_L": arr["harvest"], "water_spilled_L": arr["overflow"], "water_moved_to_delivered_tank_L": arr["xfer"],
        "water_used_from_system_L": arr["fromR"], "household_demand_L": arr["use"], "regular_truck_delivery_L": arr["delivered"],
        "truck_water_needed_with_system_L": arr["emerg_need"], "truck_water_needed_without_system_L": arr["emerg_need0"],
        "unmet_demand_with_system_L": arr["unmet"], "unmet_demand_without_system_L": arr["unmet0"],
        "heating_litres_boiled_low": arr["boil_lo"], "heating_litres_boiled_high": arr["boil_hi"]})
    num = daily.select_dtypes("number").columns
    daily[num] = daily[num].round(3)
    daily.to_csv(run_dir / "csv" / "historical_daily_simulation.csv", index=False)
    daily_base = daily

    # ---- summary by year type ----
    tbl = allrows.copy()
    tbl["year_type"] = np.where(tbl.el_nino_year.astype(bool), "El Niño year", "Normal year")
    keys = ["water_collected_L", "water_used_from_system_L", "water_spilled_L", "truck_deliveries_saved",
            "savings_trucks_PEN_low", "savings_trucks_PEN_high", "savings_heating_PEN_low", "savings_heating_PEN_high",
            "savings_total_PEN_low", "savings_total_PEN_high", "savings_total_PEN_mid", "days_short_avoided"]
    summ = tbl.groupby(["tank_label", "roof_label", "roof_area_m2", "year_type"])[keys + ["rain_mm"]].mean().round(2).reset_index()
    summ.insert(4, "n_years", tbl.groupby(["tank_label", "roof_label", "roof_area_m2", "year_type"]).size().values)
    summ.to_csv(run_dir / "csv" / "historical_summary_by_year_type.csv", index=False)

    make_figures(cfg, run_dir, s, ry, daily_base, tbl, classes, roofs, base_roof, en_set)
    log(f"[step 1] wrote historical CSVs and figures to {run_dir}")
    return dict(daily=daily_base, table=tbl, classes=classes, base_roof=base_roof)


# =========================================================================================
# figures
# =========================================================================================
def make_figures(cfg, run_dir, s, ry, daily, tbl, classes, roofs, base_roof, en_set):
    import matplotlib.pyplot as plt
    tt0 = cfg.tank_types[0]
    base = tbl[(tbl.tank_type == tt0["key"]) & (tbl.roof_class == classes.roof_class.iloc[len(classes) // 2])].copy()
    if base.empty:
        base = tbl[tbl.tank_type == tt0["key"]].copy()
    base["is_en"] = base.el_nino_year.astype(bool)
    yrs = base.rain_year_used.astype(int).values
    unit_txt = f"{tt0['label']}, {base.roof_area_m2.iloc[0]:.0f} m² roof"

    # 1.1 annual rain
    fig, ax = F.new_fig()
    en = base.is_en.values
    ax.bar(yrs, base.rain_mm, color=np.where(en, F.RED, F.BLUE), alpha=0.85)
    for y_, v in zip(yrs[en], base.rain_mm[en]):
        ax.annotate(f"{v:,.0f}", (y_, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
    nm = base.rain_mm[~en]
    ax.axhline(nm.mean(), color="k", ls="--", lw=1, label=f"Normal-year mean ({nm.mean():.0f} mm)")
    ax.axhline(nm.median(), color="k", ls=":", lw=1, label=f"Normal-year median ({nm.median():.0f} mm)")
    ax.set(xlabel="Rain-year (Sep-Aug, named by the year it ends)", ylabel="Annual rainfall (mm)")
    ax.grid(axis="y", ls="--", alpha=0.4)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=F.RED, label="El Niño rain-year"), Patch(color=F.BLUE, label="Normal rain-year")] + ax.get_legend_handles_labels()[0])
    F.finish(fig, run_dir, STEP, 1, "Historical annual rainfall at Lobitos, El Niño years highlighted",
             f"{len(base)} complete rain-years from the PISCO daily record. The {int(en.sum())} El Niño years hold {base.rain_mm[en].sum() / base.rain_mm.sum():.0%} of all rain; "
             "2017 and 2023 were far smaller than 1983 and 1998, so 'El Niño' is not one uniform kind of year.", "annual_rain")

    # 1.2 monthly rain
    d = s.to_frame("mm")
    d["ry"], d["m"] = ry, s.index.month
    d = d[d.ry.isin(yrs)]
    mt = d.groupby(["ry", "m"]).mm.sum().unstack("m")[F.MONTH_ORDER]
    isen = mt.index.isin(list(en_set))
    fig, ax = F.new_fig()
    x = np.arange(12)
    for off, vals, col, lab in ((-0.2, mt[isen].mean().values, F.RED, f"El Niño years (n={int(isen.sum())})"),
                                (0.2, mt[~isen].mean().values, F.BLUE, f"Normal years (n={int((~isen).sum())})")):
        bars = ax.bar(x + off, vals, 0.4, color=col, alpha=0.85, label=lab)
        for b in bars:
            ax.annotate(f"{b.get_height():.0f}" if b.get_height() >= 10 else f"{b.get_height():.1f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                        xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(F.MONTH_LABELS)
    ax.set(ylabel="Average rainfall per month (mm)", xlabel="Month (rain-year runs Sep to Aug)"); ax.grid(axis="y", ls="--", alpha=0.4); ax.legend()
    F.finish(fig, run_dir, STEP, 2, "Average monthly rainfall: El Niño years vs normal years",
             "Each bar is the mean of the monthly totals over the years in the group. El Niño rain falls mainly December to May; normal years are close to dry all year.", "monthly_rain")

    # 1.3 daily tank levels, representative El Niño year vs normal year
    comp = daily[daily.complete_rain_year]
    ann = comp.groupby("rain_year").rain_mm.sum()
    en_years = [y for y in ann.index if y in en_set]
    no_years = [y for y in ann.index if y not in en_set]
    y_en = min(en_years, key=lambda y: abs(ann[y] - ann[en_years].mean()))
    y_no = min(no_years, key=lambda y: abs(ann[y] - ann[no_years].median()))
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), sharey=True)
    for ax, y_, ttl in ((axes[0], y_en, f"El Niño year {y_en - 1}/{y_en} (closest to the El Niño average, {ann[y_en]:,.0f} mm)"),
                        (axes[1], y_no, f"Normal year {y_no - 1}/{y_no} (closest to the normal-year median, {ann[y_no]:,.0f} mm)")):
        g = comp[comp.rain_year == y_]
        xs = np.arange(len(g))
        ax.stackplot(xs, g.rain_tank_L, g.delivered_tank_L, colors=[F.BLUE, F.ORANGE], alpha=0.85, labels=["Rain tank", "Delivered (truck) tank"])
        ax.set_xlim(0, len(g) - 1); ax.set_ylim(0, cfg.params["ncap"] + tt0["tank_L"] + 100)
        ticks = [i for i, dt in enumerate(g.date) if dt.day == 1]
        ax.set_xticks(ticks); ax.set_xticklabels([g.date.iloc[i].strftime("%b") for i in ticks])
        ax.set_ylabel("Water in tanks (L)"); ax.set_title(ttl, fontsize=10)
        ax2 = ax.twinx(); ax2.bar(xs, g.rain_mm, width=1.0, color="0.45", alpha=0.6, label="Daily rain (mm, right axis, inverted)")
        ax2.set_ylim(max(g.rain_mm.max() * 3, 1), 0); ax2.set_ylabel("Rain (mm/day, inverted)")
        ax.grid(axis="y", ls="--", alpha=0.4)
    h1, l1 = axes[0].get_legend_handles_labels(); h2, l2 = axes[0].figure.axes[2].get_legend_handles_labels()
    axes[0].legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)
    F.finish(fig, run_dir, STEP, 3, f"Day-by-day tank levels in a typical El Niño year and a typical normal year ({unit_txt})",
             "The delivered tank follows the regular 14-day truck cycle. In the El Niño year the rain tank fills from January and carries the household for months; in the normal year it barely holds any water.", "daily_tanks")

    # 1.4 where the collected water goes
    fig, ax = F.new_fig()
    used, spill = base.water_used_from_system_L.values, base.water_spilled_L.values
    other = np.maximum(base.water_collected_L.values - used - spill, 0)
    ax.bar(yrs, used, color=F.BLUE, label="Used by the household from the rain tank")
    ax.bar(yrs, spill, bottom=used, color=F.ORANGE, label="Spilled (tanks full)")
    ax.bar(yrs, other, bottom=used + spill, color="0.7", label="Moved to the delivered tank / left in storage")
    for y_ in yrs[en]:
        ax.annotate("El Niño", (y_, (used + spill + other)[yrs == y_][0]), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=F.RED)
    ax.set(xlabel="Rain-year", ylabel="Water collected by the roof (L per year)"); ax.grid(axis="y", ls="--", alpha=0.4); ax.legend(loc="upper left")
    F.finish(fig, run_dir, STEP, 4, f"Where the collected rainwater goes each year ({unit_txt})",
             "Bar height = water the roof delivered to the tank after the first flush. In wet years a large part spills because the tank is small compared with the rain; in normal years almost everything collected is used.", "water_balance")

    # 1.5 truck water needed with vs without
    fig, ax = F.new_fig()
    w = 0.4
    ax.bar(yrs - w / 2, base.truck_water_needed_without_system_L / 1000, w, color="0.55", label="Without the rain system")
    ax.bar(yrs + w / 2, base.truck_water_needed_with_system_L / 1000, w, color=F.BLUE, label="With the rain system")
    ax.set(xlabel="Rain-year", ylabel="Extra truck water needed (m³ per year)"); ax.grid(axis="y", ls="--", alpha=0.4); ax.legend()
    F.finish(fig, run_dir, STEP, 5, f"Extra truck water the household must buy, with and without the system ({unit_txt})",
             "Extra truck water is demand that regular deliveries cannot meet while roads are open. The gap between the two bars, divided by 1.1 m³, is the number of truck orders saved.", "truck_water")

    # 1.6 shortage days
    fig, ax = F.new_fig()
    ax.bar(yrs - w / 2, base.days_short_without_system, w, color="0.55", label="Without the rain system")
    ax.bar(yrs + w / 2, base.days_short_with_system, w, color=F.BLUE, label="With the rain system")
    ax.set(xlabel="Rain-year", ylabel="Days with more than half of demand unmet"); ax.grid(axis="y", ls="--", alpha=0.4); ax.legend()
    F.finish(fig, run_dir, STEP, 6, f"Water-shortage days (road blocked) with and without the system ({unit_txt})",
             "Shortage days happen when roads are blocked and the delivered tank runs out. This benefit is real but is not included in the cash savings.", "shortage_days")

    # 1.7 saturation
    fig, ax = F.new_fig()
    ax.scatter(base.rain_mm[~en], base.water_used_from_system_L[~en], color=F.BLUE, s=35, label="Used from rain tank, normal years")
    ax.scatter(base.rain_mm[en], base.water_used_from_system_L[en], color=F.RED, s=55, label="Used from rain tank, El Niño years")
    ax.scatter(base.rain_mm, base.water_collected_L, facecolors="none", edgecolors="k", s=35, label="Collected by the roof (all years)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set(xlabel="Annual rainfall (mm, log scale)", ylabel="Litres per year (log scale)"); ax.grid(ls="--", alpha=0.4, which="both"); ax.legend()
    F.finish(fig, run_dir, STEP, 7, f"Rainfall vs water collected and used: the tank saturates ({unit_txt})",
             "Collected water keeps rising with rain, but water actually used levels off because the tank size and the household's demand cap it. This is why savings jump in El Niño years but do not grow in proportion to rain.", "saturation")

    # 1.8 savings by unit
    t2 = tbl.copy(); t2["year_type"] = np.where(t2.el_nino_year.astype(bool), "El Niño", "Normal")
    g = t2.groupby(["tank_label", "roof_area_m2", "year_type"])[["savings_total_PEN_low", "savings_total_PEN_high", "savings_total_PEN_mid"]].mean().reset_index()
    units = g[["tank_label", "roof_area_m2"]].drop_duplicates().values.tolist()
    fig, ax = F.new_fig()
    xs = np.arange(len(units))
    for off, yt, col in ((-0.2, "Normal", F.BLUE), (0.2, "El Niño", F.RED)):
        vals = [g[(g.tank_label == u[0]) & (g.roof_area_m2 == u[1]) & (g.year_type == yt)] for u in units]
        mid = np.array([v.savings_total_PEN_mid.iloc[0] for v in vals]); lo = np.array([v.savings_total_PEN_low.iloc[0] for v in vals]); hi = np.array([v.savings_total_PEN_high.iloc[0] for v in vals])
        ax.bar(xs + off, mid, 0.4, color=col, alpha=0.85, yerr=[mid - lo, hi - mid], capsize=3, label=f"{yt} years (bar = mid price, whisker = low to high price)")
        for xx, m, h_ in zip(xs + off, mid, hi):
            ax.annotate(f"S/{m:,.0f}", (xx, h_), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(xs); ax.set_xticklabels([f"{F.wrap(u[0], 22)}\n{u[1]:.0f} m² roof" for u in units], fontsize=8)
    ax.set(ylabel="Cash saved per unit per year (S/): trucks + heating"); ax.grid(axis="y", ls="--", alpha=0.4); ax.legend(fontsize=8)
    F.finish(fig, run_dir, STEP, 8, "Average yearly cash saved per unit by tank type and roof size, El Niño vs normal years",
             "Cash saved = avoided extra truck orders plus avoided LPG for boiling drinking water. Capex, opex and product price are NOT deducted (do that in Excel). Historical record, 1982-2025.", "savings_by_unit")

    # 1.9 roofs
    if roofs is not None:
        fig, ax = F.new_fig()
        ax.hist(roofs, bins=min(25, max(8, len(roofs) // 5)), color=F.BLUE, alpha=0.75)
        edges = [classes.roof_area_m2.iloc[i] for i in range(len(classes))]
        for e in edges:
            ax.axvline(e, color=F.RED, ls="--", lw=1)
        ax.set(xlabel="Usable roof area (m²)", ylabel="Houses in sample")
        ax.text(0.98, 0.95, "Red lines = simulated size classes\n(median of each equal-count class)", transform=ax.transAxes, ha="right", va="top", fontsize=9)
        F.finish(fig, run_dir, STEP, 9, f"Roof-area sample used for the simulation (n = {len(roofs)} houses)",
                 f"Footprints filtered to {cfg.roof_min_m2:g}-{cfg.roof_max_m2:g} m² and multiplied by the usable fraction {cfg.roof_usable_fraction:g}. Roofs are grouped into {cfg.roof_n_classes} equal-count classes.", "roof_sample")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="outputs/step1_test")
    a = ap.parse_args()
    run(load_config(a.config), a.out)
