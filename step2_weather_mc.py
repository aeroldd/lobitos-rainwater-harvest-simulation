# -*- coding: utf-8 -*-
"""
STEP 2 - Monte Carlo weather: approximate the next 20 years of rain, many times over.

Reads : csv/historical_daily_simulation.csv  (written by step 1; only its rain, rain-year and El Niño columns are used)
Writes: csv/weather_plan_<scenario>.csv         one row per (realisation, project year): which REAL rain-year was drawn   (compact)
        csv/weather_daily_examples_<scenario>.csv  the first few realisations as daily rain in the same layout as the original
                                                   rain CSV  (date, mm  + labels).  --write-daily-all writes every realisation.
        csv/weather_scenarios_summary.csv, figures/fig2_*.png

HOW A FUTURE IS BUILT (per realisation, per project year):
  1. decide whether the year is an El Niño (wet) year, according to the scenario rule
       - probability : each year is El Niño with probability p (default = historical frequency, 4 of 44 years)
       - gap_range   : gaps between El Niño years are drawn at random from gap_min..gap_max whole years
       - fixed_gap   : every <gap> years from <first_year>
       - none        : never
  2. an El Niño year gets the daily rain of a randomly chosen REAL El Niño rain-year (1983, 1998, 2017 or 2023);
     any other year gets the daily rain of a randomly chosen REAL normal rain-year.
Real years are used whole, so storms stay clustered and the heavy tail of rainfall is kept (nothing is fitted).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import engine as E
import figures as F
from config import load_config

STEP = 2


# =========================================================================================
# library of real years
# =========================================================================================
def load_year_library(daily_csv):
    d = pd.read_csv(daily_csv, parse_dates=["date"])
    d = d[d.complete_rain_year]
    years, arrays, flags = [], [], []
    for ry, g in d.groupby("rain_year"):
        arrays.append(E.fold_leap_day(g.rain_mm.values, g.date))
        years.append(int(ry)); flags.append(bool(g.el_nino_year.iloc[0]))
    return np.array(years), np.vstack(arrays), np.array(flags)       # (n_years,), (n_years, 365), (n_years,)


def synthetic_dates(horizon, start="2026-09-01"):
    idx = pd.date_range(start, periods=int(horizon * 366.5), freq="D")
    idx = idx[~((idx.month == 2) & (idx.day == 29))]
    return idx[: horizon * 365]


# =========================================================================================
# El Niño schedules
# =========================================================================================
def stationary_first(rng, gmin, gmax):
    gaps = np.arange(gmin, gmax + 1)
    ks = np.arange(1, gmax + 1)
    pk = np.array([(gaps >= k).mean() for k in ks]) / gaps.mean()
    return int(rng.choice(ks, p=pk))


def make_flags(rng, scen, n_real, horizon, p_hist):
    """bool array (n_real, horizon): True = El Niño in that project year (column 0 = project year 1)."""
    f = np.zeros((n_real, horizon), bool)
    kind = scen["kind"]
    if kind == "probability":
        p = scen.get("p_wet") or p_hist
        f = rng.random((n_real, horizon)) < p
    elif kind == "gap_range":
        gmin, gmax = scen["gap_min"], scen["gap_max"]
        for r in range(n_real):
            if scen.get("force_year1_el_nino", True):
                f[r, 0] = True
                t = 1 + int(rng.integers(gmin, gmax + 1))
            else:
                t = scen.get("first_year") or stationary_first(rng, gmin, gmax)
            while t <= horizon:
                f[r, t - 1] = True
                t += int(rng.integers(gmin, gmax + 1))
    elif kind == "fixed_gap":
        t = scen.get("first_year", 1)
        while t <= horizon:
            f[:, t - 1] = True
            t += scen["gap"]
    elif kind == "none":
        pass
    else:
        raise ValueError(f"unknown scenario kind {kind}")

    if kind != "none" and scen.get("force_year1_el_nino", True):
        f[:, 0] = True
    return f


def make_plan(rng, flags, years, is_en):
    en_idx, no_idx = np.where(is_en)[0], np.where(~is_en)[0]
    n_real, horizon = flags.shape
    pick = np.where(flags, en_idx[rng.integers(0, len(en_idx), flags.shape)], no_idx[rng.integers(0, len(no_idx), flags.shape)])
    return pd.DataFrame({"realisation": np.repeat(np.arange(1, n_real + 1), horizon),
                         "project_year": np.tile(np.arange(1, horizon + 1), n_real),
                         "el_nino_year": flags.ravel(),
                         "source_rain_year": years[pick].ravel()})


def expand_plan(plan_r, years, arrays):
    """One realisation's plan rows -> daily rain array (horizon x 365 values)."""
    index = {int(y): i for i, y in enumerate(years)}
    return np.concatenate([arrays[index[int(y)]] for y in plan_r.source_rain_year.values])


# =========================================================================================
# run
# =========================================================================================
def run(cfg, run_dir, daily_csv=None, write_daily_all=False, log=print):
    run_dir = Path(run_dir)
    csv_dir = run_dir / "csv"; csv_dir.mkdir(parents=True, exist_ok=True)
    daily_csv = daily_csv or csv_dir / "historical_daily_simulation.csv"
    years, arrays, is_en = load_year_library(daily_csv)
    n_years, n_en = len(years), int(is_en.sum())
    p_hist = n_en / n_years
    H, N = cfg.horizon_years, cfg.n_realisations
    log(f"[step 2] {n_years} real rain-years ({n_en} El Niño, historical frequency {p_hist:.1%}); {N} realisations x {H} years per scenario")
    dates = synthetic_dates(H)
    plans, summ = {}, []
    hist_annual = arrays.sum(1)
    for k, scen in enumerate(cfg.scenarios):
        rng = np.random.default_rng(cfg.seed + 1000 + k)
        flags = make_flags(rng, scen, N, H, p_hist)
        plan = make_plan(rng, flags, years, is_en)
        plan.insert(0, "scenario", scen["title"])
        plan.to_csv(csv_dir / f"weather_plan_{scen['key']}.csv", index=False)
        nex = N if write_daily_all else min(cfg.export_daily_examples, N)
        chunks = []
        for r in range(1, nex + 1):
            pr = plan[plan.realisation == r]
            rain = expand_plan(pr, years, arrays)
            chunks.append(pd.DataFrame({"realisation": r, "project_year": np.repeat(pr.project_year.values, 365), "date": dates, "mm": rain.round(3),
                                        "source_rain_year": np.repeat(pr.source_rain_year.values, 365), "el_nino_year": np.repeat(pr.el_nino_year.values, 365)}))
        pd.concat(chunks).to_csv(csv_dir / f"weather_daily_examples_{scen['key']}.csv", index=False)
        ann = np.array([arrays[list(years).index(y)].sum() for y in plan.source_rain_year.values]).reshape(N, H)
        summ.append({"scenario": scen["title"], "mean_el_nino_years_per_20": flags.sum(1).mean(), "share_of_years_el_nino": flags.mean(),
                     "mean_annual_rain_mm": ann.mean(), "median_annual_rain_mm": np.median(ann), "p10_20yr_total_mm": np.percentile(ann.sum(1), 10),
                     "p90_20yr_total_mm": np.percentile(ann.sum(1), 90)})
        plans[scen["key"]] = dict(flags=flags, plan=plan, annual=ann)
        log(f"[step 2]   {scen['short']}: {flags.sum(1).mean():.2f} El Niño years per {H} (share {flags.mean():.1%})")
    summ.append({"scenario": "Historical record (1982-2025, for comparison)", "mean_el_nino_years_per_20": p_hist * H, "share_of_years_el_nino": p_hist,
                 "mean_annual_rain_mm": hist_annual.mean(), "median_annual_rain_mm": np.median(hist_annual), "p10_20yr_total_mm": np.nan, "p90_20yr_total_mm": np.nan})
    pd.DataFrame(summ).round(2).to_csv(csv_dir / "weather_scenarios_summary.csv", index=False)
    make_figures(cfg, run_dir, plans, years, arrays, is_en, p_hist)
    log(f"[step 2] wrote weather CSVs and figures to {run_dir}")
    return plans


# =========================================================================================
# figures
# =========================================================================================
def make_figures(cfg, run_dir, plans, years, arrays, is_en, p_hist):
    import matplotlib.pyplot as plt
    H, N = cfg.horizon_years, cfg.n_realisations
    scens = cfg.scenarios
    cols = F.SCEN_COLOURS

    # 2.1 number of El Niño years
    fig, ax = F.new_fig()
    for s, c in zip(scens, cols):
        n_ = plans[s["key"]]["flags"].sum(1)
        cnt = np.bincount(n_, minlength=H + 1) / N
        ax.plot(range(len(cnt)), cnt, marker="o", color=c, lw=2, label=f"{F.wrap(s['title'], 75)}  (mean {n_.mean():.1f})")
    ax.axvline(p_hist * H, color="k", ls="--", lw=1)
    ax.text(p_hist * H + 0.1, ax.get_ylim()[1] * 0.97, f"historical rate\n{p_hist * H:.1f} per {H} yrs", fontsize=8, va="top")
    ax.set_xlim(-0.5, 12); ax.set(xlabel=f"Number of El Niño years in {H} project years", ylabel=f"Share of the {N} realisations")
    ax.grid(ls="--", alpha=0.4); ax.legend(fontsize=7.5)
    F.finish(fig, run_dir, STEP, 1, f"How many El Niño years does each rule produce in {H} years?",
             "Dots are the share of the realisations that contain that many El Niño years; legend gives the mean. The dashed line is the real record. "
             "A rule whose mean is well above the dashed line assumes El Niño happens more often than it did in 1982-2025.", "n_el_nino")

    # 2.2 gaps between El Niño years
    fig, ax = F.new_fig()
    for s, c in zip(scens, cols):
        fl = plans[s["key"]]["flags"]
        gaps = np.concatenate([np.diff(np.where(r)[0]) for r in fl if r.sum() > 1]) if (fl.sum(1) > 1).any() else np.array([])
        if len(gaps):
            cnt = np.bincount(gaps, minlength=H) / len(gaps)
            ax.plot(range(1, len(cnt)), cnt[1:], marker="o", color=c, lw=2, label=f"{F.wrap(s['title'], 75)}")
    ax.set(xlabel="Years between consecutive El Niño years", ylabel="Share of gaps", xlim=(0.5, H)); ax.grid(ls="--", alpha=0.4); ax.legend(fontsize=7.5)
    F.finish(fig, run_dir, STEP, 2, "Gaps between El Niño years under each rule",
             "Only gaps inside the 20-year window are counted, so long gaps are under-represented. The 2-7 rule gives gaps of 2 to 7 years only; the historical-frequency rule gives gaps of any length, mostly short but sometimes very long.", "gaps")

    # 2.3 example schedules
    n = len(scens)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    for ax, s in zip(axes.ravel(), scens):
        fl = plans[s["key"]]["flags"]
        for r in range(15):
            yrs_ = np.where(fl[r])[0] + 1
            ax.scatter(yrs_, np.full(len(yrs_), r), color=F.RED, s=30)
        ax.set_title(F.wrap(s["title"], 62), fontsize=8.5); ax.set_xlim(0.5, H + 0.5); ax.set_yticks([]); ax.grid(axis="x", ls="--", alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("Project year")
    F.finish(fig, run_dir, STEP, 3, "Example El Niño schedules (15 of the realisations for each rule)",
             "Each row is one possible 20-year future; a red dot marks a project year drawn as an El Niño year. Under the base case El Niños are rare and arrive at random times; under the optimistic rule they recur every 2-7 years.", "schedules")

    # 2.4 realism check: annual rain generated vs real
    fig, ax = F.new_fig()
    data = [arrays.sum(1)] + [plans[s["key"]]["annual"].ravel() for s in scens]
    labels = ["Real record\n(44 yrs)"] + [F.wrap(s["short"], 20) for s in scens]
    bp = ax.boxplot(data, whis=(5, 95), showfliers=False, patch_artist=True, showmeans=True)
    for patch, c in zip(bp["boxes"], ["0.6"] + cols):
        patch.set_facecolor(c); patch.set_alpha(0.6)
    ax.set_xticks(range(1, len(data) + 1)); ax.set_xticklabels(labels, fontsize=8)
    ax.set_yscale("log"); ax.set(ylabel="Annual rainfall of a simulated year (mm, log scale)"); ax.grid(axis="y", ls="--", alpha=0.4, which="both")
    for i, d_ in enumerate(data, 1):
        ax.annotate(f"mean {np.mean(d_):.0f}", (i, np.percentile(d_, 95)), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8)
    F.finish(fig, run_dir, STEP, 4, "Realism check: are the simulated years like the real years?",
             "Box = 25-75%, whiskers = 5-95%, triangle = mean. The medians match the real record because only real years are drawn; the means differ only through how often wet El Niño years are included, which is exactly what each rule controls.", "realism")

    # 2.5 total 20-year rain
    fig, ax = F.new_fig()
    for s, c in zip(scens, cols):
        tot = plans[s["key"]]["annual"].sum(1)
        ax.hist(tot, bins=40, density=True, histtype="step", lw=2, color=c, label=f"{F.wrap(s['title'], 75)}  (median {np.median(tot):,.0f} mm)")
    ax.set(xlabel=f"Total rainfall over {H} project years (mm)", ylabel="Density"); ax.grid(ls="--", alpha=0.4); ax.legend(fontsize=7.5)
    F.finish(fig, run_dir, STEP, 5, f"Distribution of the total {H}-year rainfall under each rule",
             "Total rain is dominated by how many El Niño years occur and which real El Niño year is drawn (1998 delivered 1,356 mm, 2023 only 271 mm). The spread is why a single 'average' projection can mislead.", "total_rain")

    # 2.6 monthly climate check
    fig, ax = F.new_fig()
    m_hist = np.array([arrays[:, :].reshape(len(years), 365)[:, _month_slice(m)].sum(1).mean() for m in F.MONTH_ORDER])
    ax.plot(range(12), m_hist, color="k", lw=3, marker="s", label="Real record (1982-2025)")
    for s, c in zip(scens, cols):
        pr = plans[s["key"]]["plan"]
        idx = {int(y): i for i, y in enumerate(years)}
        vals = np.array([arrays[idx[int(y)]] for y in pr.source_rain_year.values[:: max(1, len(pr) // 4000)]])
        mm = np.array([vals[:, _month_slice(m)].sum(1).mean() for m in F.MONTH_ORDER])
        ax.plot(range(12), mm, color=c, lw=2, marker="o", label=F.wrap(s["title"], 75))
    ax.set_xticks(range(12)); ax.set_xticklabels(F.MONTH_LABELS)
    ax.set(ylabel="Average rainfall per month (mm)", xlabel="Month (rain-year runs Sep to Aug)"); ax.grid(ls="--", alpha=0.4); ax.legend(fontsize=7.5)
    F.finish(fig, run_dir, STEP, 6, "Seasonality check: average monthly rainfall in the simulated futures vs the real record",
             "The simulated years keep the real seasonal pattern (rain concentrated from December to May). Differences between lines are entirely due to the number of El Niño years each rule includes.", "monthly_check")

    # 2.7 example sequences, base case
    s0 = scens[0]
    pr = plans[s0["key"]]["plan"]
    idx = {int(y): i for i, y in enumerate(years)}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharey=True)
    for r, ax in enumerate(axes.ravel(), 1):
        q = pr[pr.realisation == r]
        rain = np.array([arrays[idx[int(y)]].sum() for y in q.source_rain_year])
        ax.bar(q.project_year, rain, color=np.where(q.el_nino_year, F.RED, F.BLUE), alpha=0.85)
        for t_, y_, v_ in zip(q.project_year, q.source_rain_year, rain):
            ax.text(t_, v_ * 1.1, f"'{str(int(y_))[2:]}", ha="center", fontsize=6.5, rotation=90)
        ax.set_yscale("log"); ax.set_ylim(8, 4000); ax.set_title(f"Example realisation {r}", fontsize=9.5); ax.grid(axis="y", ls="--", alpha=0.4)
    for ax in axes[1]:
        ax.set_xlabel("Project year")
    for ax in axes[:, 0]:
        ax.set_ylabel("Annual rain (mm, log scale)")
    F.finish(fig, run_dir, STEP, 7, f"Four example simulated 20-year rainfall sequences ({s0['short'].split(':')[0]}: {F.wrap(s0['short'].split(': ', 1)[1], 60)})".replace("\n", " "),
             "Each bar is the annual rain of the real rain-year drawn for that project year (label = year drawn, e.g. '98 means 1997/98). Red = El Niño year. Log scale because El Niño years are 5-25 times wetter than normal years.", "examples")


def _month_slice(m):
    """Day-of-rain-year slice of a calendar month on the 365-day Sep-Aug calendar."""
    days = {9: 30, 10: 31, 11: 30, 12: 31, 1: 31, 2: 28, 3: 31, 4: 30, 5: 31, 6: 30, 7: 31, 8: 31}
    start = 0
    for mm in F.MONTH_ORDER:
        if mm == m:
            return slice(start, start + days[m])
        start += days[mm]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="outputs/step1_test")
    ap.add_argument("--daily-csv", default=None, help="historical daily simulation CSV from step 1")
    ap.add_argument("--n-realisations", type=int, default=None)
    ap.add_argument("--write-daily-all", action="store_true")
    a = ap.parse_args()
    c = load_config(a.config)
    if a.n_realisations:
        c.n_realisations = a.n_realisations
    run(c, a.out, a.daily_csv, a.write_daily_all)
