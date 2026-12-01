# -*- coding: utf-8 -*-
"""
report_pdf.py - compile one PDF from a finished run folder: summary, methodology, parameters, tables, all numbered figures,
data dictionary. Run alone:  python report_pdf.py --out outputs/<run_id>
"""
import argparse
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from config import load_config


def _esc(s):
    return str(s).replace("$", r"\$")


def _text_pages(pdf, text, title, per_page=58, width=135, size=8.3):
    text = _esc(text)
    lines = []
    for ln in text.splitlines():
        lines.extend(textwrap.wrap(ln, width, subsequent_indent="      ", replace_whitespace=False) or [""])
    for k in range(0, len(lines), per_page):
        f = plt.figure(figsize=(11, 8.5))
        f.text(0.04, 0.965, title + (" (continued)" if k else ""), fontsize=13, fontweight="bold", va="top")
        f.text(0.04, 0.925, "\n".join(lines[k:k + per_page]), fontsize=size, family="monospace", va="top")
        pdf.savefig(f); plt.close(f)


def _table_page(pdf, df, title, note="", fs=7.5, wrap_cols=None):
    f = plt.figure(figsize=(11, 8.5))
    f.text(0.04, 0.955, title, fontsize=13, fontweight="bold", va="top")
    ax = f.add_axes([0.02, 0.12, 0.96, 0.78]); ax.axis("off")
    d = df.copy().astype(object).applymap(_esc) if hasattr(pd.DataFrame, "applymap") else df.copy().astype(object).map(_esc)
    for c in (wrap_cols or []):
        d[c] = d[c].astype(str).map(lambda s: "\n".join(textwrap.wrap(s, 52)))
    tb = ax.table(cellText=d.values, colLabels=[textwrap.fill(str(c), 14) for c in d.columns], loc="upper center", cellLoc="left")
    tb.auto_set_font_size(False); tb.set_fontsize(fs); tb.scale(1, 2.9 if wrap_cols else 1.6)
    tb.auto_set_column_width(list(range(len(d.columns))))
    f.text(0.04, 0.07, "\n".join(textwrap.wrap(_esc(note), 160)), fontsize=8.5, va="top")
    pdf.savefig(f); plt.close(f)


def build(cfg, run_dir, manifest=None):
    run_dir = Path(run_dir)
    csv = run_dir / "csv"
    fx = cfg.fx_pen_per_usd
    unit = pd.read_csv(csv / "scenario_comparison_per_unit.csv")
    fleet = pd.read_csv(csv / "scenario_comparison_fleet.csv")
    weather = pd.read_csv(csv / "weather_scenarios_summary.csv")
    hist = pd.read_csv(csv / "historical_summary_by_year_type.csv")

    # ---------------- headline text ----------------
    L = [f"LOBITOS RAINWATER HARVESTING - SIMULATION REPORT",
         f"{cfg.n_realisations} Monte Carlo realisations x {cfg.horizon_years} years per scenario, {cfg.n_houses} houses. Money = cash saved only (avoided truck water + avoided LPG).",
         f"NO capex, opex, product price or grants are included (done in Excel). Amounts in S/ (soles); US$ at S/{fx:g} per US$1.", ""]
    for _, s in fleet.iterrows():
        L.append(s.scenario)
        L.append(f"   El Niño years per {cfg.horizon_years} yrs: {s.mean_el_nino_years:.1f}   |   all {cfg.n_houses} houses, {cfg.horizon_years}-yr cash saved: median S/{s.fleet_cum20_savings_PEN_mid_median:,.0f} (US${s.fleet_cum20_savings_PEN_mid_median / fx:,.0f}),"
                 f" 10-90%: S/{s.fleet_cum20_savings_PEN_mid_p10:,.0f} to S/{s.fleet_cum20_savings_PEN_mid_p90:,.0f}")
        for _, u in unit[unit.scenario == s.scenario].iterrows():
            L.append(f"      {u.tank_label}, {u.roof_area_m2:.0f} m²: S/{u.annual_savings_PEN_mid_mean:,.0f} per year on average (US${u.annual_savings_PEN_mid_mean / fx:,.0f}); "
                     f"{cfg.horizon_years}-yr total median S/{u.cum20_savings_PEN_mid_median:,.0f} (10-90%: S/{u.cum20_savings_PEN_mid_p10:,.0f} to S/{u.cum20_savings_PEN_mid_p90:,.0f})")
        L.append("")
    L += ["HOW TO READ THIS",
          "  * The base case uses the historical El Niño frequency; the 2-7 year rule is an optimistic case (about 2.4 times more El Niño years than 1982-2025).",
          "  * Unit = one tank type on one roof size. 'Cash saved' is before any capital cost; compute NPV, payback and prices in Excel from the CSV exports.",
          "  * Only 4 El Niño years exist in the record, so every El Niño result rests on 4 real events (1983, 1998, 2017, 2023)."]
    headline = "\n".join(L)

    p = cfg.params
    method = f"""
METHODOLOGY

1. DATA   Daily PISCO rainfall for Lobitos ({Path(cfg.rain_csv).name}). Rain-years run Sep-Aug and are named by the year they end in; only complete years are used. El Niño rain-years
   (hand-picked): {sorted(cfg.el_nino_rain_years)}. All other complete years are 'normal'.

2. STEP 1 - HISTORICAL SIMULATION   The daily tank simulator (engine.py) runs on the real 1981-2025 record for each tank type and roof class. Each day: roof runoff = roof area x {p['coef']} x (rain - {p['first_flush']} mm first flush);
   the rain tank ({', '.join(f"{t['tank_L']:,.0f} L" for t in cfg.tank_types)}) fills and spills when full (spill can top up the truck-delivered tank during storms); a {p['ncap']:,.0f} L delivered tank is refilled by truck every {p['interval']} days unless the road is blocked
   (rain >= {p['trig1']} mm/day or >= {p['trig3']} mm in 3 days, plus {p['lag']} days). Household demand is {p['use_norm']:g} L/day ({p['use_cons']:g} L/day on blocked days, {p['people']} people). The delivered tank is used first, the rain tank second.
   Shortfall on open roads is bought as extra {p['ncap']:,.0f} L truck orders (S/{p['truck_price_low']:g}-{p['truck_price_high']:g} each). A counterfactual household without the system is simulated alongside.
   Savings: trucks saved = (truck water needed without - with the system) / {p['ncap']:,.0f} L (fractional, no rounding); heating saved = rain-tank water boiled ({p['boil_lpd_low']:g}-{p['boil_lpd_high']:g} L per person per day) x LPG cost per litre.

3. STEP 2 - MONTE CARLO WEATHER   {cfg.n_realisations} possible {cfg.horizon_years}-year futures per scenario. In each project year the rule decides whether it is an El Niño (wet) year; an El Niño year receives the daily rain of a randomly chosen real El Niño
   rain-year, any other year a randomly chosen real normal rain-year. Whole real years are used so storm clustering and the heavy tail of rainfall are preserved; no distribution is fitted. Rules: base case = each year is El Niño with the historical
   probability (4/44); optimistic = gaps of 2-7 years drawn at random; spreadsheet-style = every 7 years from year 1; dry worst case = none.

4. STEP 3 - SCENARIO RUNS   Each future's 20 years of daily rain (365-day years, 29 Feb folded into 28 Feb) run through the engine, tanks start empty (rain) and full (delivered), water carries over between years. Outputs per unit and year are written to wide CSVs.
   Fleet = {cfg.n_houses} houses, tank types mixed {', '.join(f"{t['share']:.0%} {t['label']}" for t in cfg.tank_types)}, roof classes weighted by their share of the roof sample. All houses are assumed installed from year 1 (build-out timing is handled in Excel).

5. ECONOMICS (EXCEL)   Not computed here. economics_*.csv holds cash saved per unit per year (trucks + heating); add capex, opex, replacements, product price and grants in Excel to build the three cash-flow streams (project, community, household).
   System cost per litre = (capex + PV of opex and replacements) / PV of water_used_from_system_L, compared with the truck price per litre in the CSV.

LIMITATIONS
  * Only {len(cfg.el_nino_rain_years)} El Niño years in the record; the two largest (1983, 1998) dominate. The El Niño list is hand-picked, and moderate events appear as wetter 'normal' years.
  * Rainfall is gridded (PISCO) data, not a local gauge. Future climate is assumed to resemble 1982-2025. No inflation or price change (constant prices).
  * Savings count avoided extra trucks and LPG only. Water security on blocked-road days (shown separately as shortage days avoided), time saved and health are not valued.
  * Each unit is simulated independently; roofs are grouped in classes (not sampled house by house); weather is the same for all houses in a realisation.
  * The 14-day delivery schedule, the road-blocking rule and the demand figures are assumptions that should be checked with local data.
"""
    param_lines = ["MODEL PARAMETERS USED (config.py)", ""]
    for k, v in p.items():
        param_lines.append(f"  {k:<22s} {v}")
    param_lines += ["", "  tank types:"] + [f"    {t['label']}: {t['tank_L']:,.0f} L, share {t['share']:.0%}" for t in cfg.tank_types]
    param_lines += ["", f"  houses: {cfg.n_houses}   roof file: {cfg.roof_file or 'none (default ' + str(cfg.roof_default_m2) + ' m²)'}   usable fraction: {cfg.roof_usable_fraction}   classes: {cfg.roof_n_classes}",
                    f"  realisations: {cfg.n_realisations}   horizon: {cfg.horizon_years} years   seed: {cfg.seed}   fx: S/{fx} per US$1", "", "  scenarios:"]
    for s in cfg.scenarios:
        param_lines.append("    - " + s["title"])
    if manifest:
        param_lines += ["", f"  run started: {manifest.get('started')}   finished: {manifest.get('finished')}   rain file md5: {manifest.get('rain_md5')}"]
    dd = pd.read_csv(csv / "data_dictionary.csv")

    pdf_path = run_dir / "report.pdf"
    with PdfPages(pdf_path) as pdf:
        _text_pages(pdf, headline, "Summary of results", per_page=48, size=8.5)
        _text_pages(pdf, method, "Methodology and limitations")
        _text_pages(pdf, "\n".join(param_lines), "Parameters used")
        w = weather.copy()
        w["scenario"] = w.scenario.str.replace("(", "(", regex=False)
        w = w.rename(columns={"mean_el_nino_years_per_20": "El Niño yrs per 20", "share_of_years_el_nino": "share El Niño", "mean_annual_rain_mm": "mean rain mm/yr",
                              "median_annual_rain_mm": "median rain mm/yr", "p10_20yr_total_mm": "20-yr rain P10", "p90_20yr_total_mm": "20-yr rain P90"})
        _table_page(pdf, w, "Table 1. Weather scenarios: what each rule produces", "Every simulated year is a real rain-year; scenarios differ only in how often El Niño years are drawn.", wrap_cols=["scenario"], fs=7)
        u = unit[["scenario", "tank_label", "roof_area_m2", "annual_savings_PEN_mid_mean", "cum20_savings_PEN_mid_p10", "cum20_savings_PEN_mid_median", "cum20_savings_PEN_mid_p90",
                  "annual_water_used_L", "annual_water_spilled_L", "annual_truck_deliveries_saved"]].copy()
        u.columns = ["Scenario", "Tank type", "Roof m²", "Avg S/ per yr (mid)", "20-yr S/ P10", "20-yr S/ median", "20-yr S/ P90", "Water used L/yr", "Water spilled L/yr", "Truck orders saved/yr"]
        for c in u.columns[3:]:
            u[c] = u[c].map(lambda v: f"{v:,.0f}" if v >= 20 else f"{v:,.2f}")
        _table_page(pdf, u, "Table 2. Cash saved per unit (S/, trucks + heating, no capex/opex)", f"Mid price = average of low and high truck and LPG prices. Divide S/ by {fx:g} for US$. P10/P90 = 10th/90th percentile over {cfg.n_realisations} realisations.", fs=6.5, wrap_cols=["Scenario"])
        f_ = fleet.copy()
        f_ = f_[["scenario", "houses", "mean_el_nino_years", "fleet_cum20_savings_PEN_mid_p10", "fleet_cum20_savings_PEN_mid_median", "fleet_cum20_savings_PEN_mid_p90", "fleet_cum20_savings_PEN_mid_mean"]]
        f_.columns = ["Scenario", "Houses", "El Niño yrs", "S/ P10", "S/ median", "S/ P90", "S/ mean"]
        for c in ["S/ P10", "S/ median", "S/ P90", "S/ mean"]:
            f_[c] = f_[c].map(lambda v: f"{v:,.0f}")
        _table_page(pdf, f_, f"Table 3. Programme-level cash saved over {cfg.horizon_years} years", "All houses installed from year 1; capex, opex and build-out timing are handled in Excel.", fs=7.5, wrap_cols=["Scenario"])
        h = hist[["tank_label", "roof_area_m2", "year_type", "n_years", "rain_mm", "water_collected_L", "water_used_from_system_L", "water_spilled_L", "truck_deliveries_saved", "savings_total_PEN_mid"]].copy()
        h.columns = ["Tank type", "Roof m²", "Year type", "Years", "Rain mm", "Collected L", "Used L", "Spilled L", "Truck orders saved", "Cash saved S/ (mid)"]
        for c in h.columns[4:]:
            h[c] = h[c].map(lambda v: f"{v:,.0f}" if abs(v) >= 20 else f"{v:,.2f}")
        _table_page(pdf, h, "Table 4. Historical record: average year by type", "Averages over the real rain-years 1982-2025 (El Niño years vs normal years).", fs=7.5)
        for png in sorted((run_dir / "figures").glob("fig*.png")):
            img = plt.imread(png)
            f = plt.figure(figsize=(11, 8.5)); ax = f.add_axes([0, 0, 1, 1]); ax.imshow(img); ax.axis("off")
            pdf.savefig(f); plt.close(f)
        _table_page(pdf, dd, "Data dictionary: columns in the Excel CSVs", "Cash savings only; add your own capex, opex, product price and grants in Excel.", fs=7, wrap_cols=["meaning"])
    return pdf_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mf = Path(a.out) / "run_manifest.json"
    import json
    print(build(load_config(a.config), a.out, json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else None))
