#!/usr/bin/env python3
"""
Lobitos household water model with three operating modes, driven by PISCO daily rainfall.
Includes:
 - Discrete emergency truck order tracking (1,100 L @ S/ 50-70)
 - Explicit total money spent WITH system vs. WITHOUT system (counterfactual)
 - 20-year forward projection starting with an El Niño year and historical recurrence
 - Automated text report export (.txt) and combined multi-page PDF of all figures (.pdf)
"""
import argparse
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

CONS, SUPP, IDLE = 0, 1, 2
MODE_NAMES = {CONS: "conservation", SUPP: "supplemental", IDLE: "not_used"}
ENSO_DEFAULT = [1983, 1998, 2017, 2023]


# ------------------------------------------------------------------ data
def load_daily(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = ["date", "mm"]
    df["date"] = pd.to_datetime(df["date"])
    s = df.set_index("date")["mm"].astype(float).sort_index()
    if s.isna().any():
        raise SystemExit("NaN values in rainfall series")
    full = pd.date_range(s.index[0], s.index[-1], freq="D")
    if len(full) != len(s):
        raise SystemExit("Gaps in daily series")
    return s


def rain_year(idx):
    return idx.year + (idx.month >= 9).astype(int)


# ------------------------------------------------------------------ parameters
def make_params(**kw):
    p = dict(area=60.0, coef=0.8, first_flush=1.0, tank=3800.0, ncap=1100.0, interval=14, people=4,
             use_norm=200.0, use_cons=80.0, trig1=10.0, trig3=20.0, lag=3,
             extra_truck_low=50.0, extra_truck_high=70.0,  # PEN per additional 1100 L order
             boil_lpd_low=2.5, boil_lpd_high=3.0, t_in=20.0, eff_low=0.40, eff_high=0.60, lhv_mj_kg=45.98,
             lpg_low=46.0, lpg_high=64.0,
             reserve_floor=-1.0,
             allow_tank_transfer=True)
    p.update(kw)
    return p


def boil_cost_per_litre(p):
    """Heat to boil 1 L from t_in to 100 C. Low bound: efficient stove + cheap LPG; high bound: the opposite."""
    kj = 4.186 * (100.0 - p["t_in"])
    kg_lo = kj / (p["eff_high"] * p["lhv_mj_kg"] * 1000.0)
    kg_hi = kj / (p["eff_low"] * p["lhv_mj_kg"] * 1000.0)
    return dict(kwh_th=kj / 3600.0, kg_lo=kg_lo, kg_hi=kg_hi,
                cost_lo=kg_lo * p["lpg_low"] / 10.0, cost_hi=kg_hi * p["lpg_high"] / 10.0)


# ------------------------------------------------------------------ simulation
def road_blocked(rain, trig1, trig3, lag):
    r = pd.Series(rain)
    trig = ((r >= trig1) | (r.rolling(3, min_periods=1).sum() >= trig3)).values
    out = np.zeros(len(trig), bool)
    left = 0
    for i, x in enumerate(trig):
        if x:
            left = lag + 1
        if left > 0:
            out[i] = True
            left -= 1
    return out


def delivery_days(blocked, interval):
    d = np.zeros(len(blocked), bool)
    nxt = interval
    for i in range(len(blocked)):
        if i >= nxt and not blocked[i]:
            d[i] = True
            nxt = i + interval
    return d


def simulate(series, p):
    rain = series.values
    n = len(rain)
    K = p["area"] * p["coef"]
    blocked = road_blocked(rain, p["trig1"], p["trig3"], p["lag"])
    deliv = delivery_days(blocked, p["interval"])
    R, N, N0 = 0.0, p["ncap"], p["ncap"]
    cum_emerg, cum_emerg0 = 0.0, 0.0

    cols = {k: np.zeros(n) for k in ("R", "N", "N0", "harvest", "overflow", "fromR", "unmet", "unmet0", "use",
                                      "delivered", "emerg_need", "emerg_need0", "extra_truck", "extra_truck0",
                                      "boil_lo", "boil_hi")}
    mode = np.zeros(n, int)

    for i in range(n):
        h = max(rain[i] - p["first_flush"], 0.0) * K
        R += h
        ov = max(R - p["tank"], 0.0)
        R -= ov

        # Optional El Nino / storm transfer: route excess/overflow into available space in delivered tank N
        if p.get("allow_tank_transfer", True) and (blocked[i] or rain[i] >= p["trig1"]):
            free_N = max(0.0, p["ncap"] - N)
            if ov > 0.0 and free_N > 0.0:
                xfer = min(ov, free_N)
                N += xfer
                ov -= xfer

        if deliv[i]:
            cols["delivered"][i] = p["ncap"] - N
            N = p["ncap"]
            N0 = p["ncap"]

        if blocked[i]:
            use = p["use_cons"]
            mode[i] = CONS
            fR = min(R, use); R -= fR
            fN = min(N, use - fR); N -= fN
            unmet = use - fR - fN
        else:
            use = p["use_norm"]
            mode[i] = SUPP if R > 1e-6 else IDLE
            if p["reserve_floor"] >= 0 and R > p["reserve_floor"]:
                fR1 = min(R - p["reserve_floor"], use); R -= fR1
            else:
                fR1 = 0.0
            fN = min(N, use - fR1); N -= fN
            fR2 = min(R, use - fR1 - fN); R -= fR2
            fR = fR1 + fR2
            unmet = use - fN - fR

        # Counterfactual (without rain system)
        fN0 = min(N0, use); N0 -= fN0
        unmet0 = use - fN0

        # When roads are open, unmet normal demand is met by paid emergency truck water
        if not blocked[i]:
            cols["emerg_need"][i] = unmet
            cols["emerg_need0"][i] = unmet0

            if unmet > 0:
                cum_emerg += unmet
                while cum_emerg > p["ncap"]:
                    cols["extra_truck"][i] += 1.0
                    cum_emerg -= p["ncap"]

            if unmet0 > 0:
                cum_emerg0 += unmet0
                while cum_emerg0 > p["ncap"]:
                    cols["extra_truck0"][i] += 1.0
                    cum_emerg0 -= p["ncap"]

            unmet = 0.0
            unmet0 = 0.0

        cols["boil_lo"][i] = min(fR, p["people"] * p["boil_lpd_low"])
        cols["boil_hi"][i] = min(fR, p["people"] * p["boil_lpd_high"])
        cols["R"][i], cols["N"][i], cols["N0"][i] = R, N, N0
        cols["harvest"][i], cols["overflow"][i], cols["fromR"][i] = h, ov, fR
        cols["unmet"][i], cols["unmet0"][i], cols["use"][i] = unmet, unmet0, use

    r = pd.DataFrame(cols, index=series.index)
    r["rain"], r["blocked"], r["mode"] = rain, blocked, mode
    r["ry"] = rain_year(r.index)
    return r


# ------------------------------------------------------------------ summaries
def yearly(r, p):
    rows = []
    cost_lo, cost_hi = p["extra_truck_low"], p["extra_truck_high"]
    bc = boil_cost_per_litre(p)

    for ry, g in r.groupby("ry"):
        if len(g) < 360:
            continue
        cons = g["mode"] == CONS
        fR_cons, fR_all = g.fromR[cons].sum(), g.fromR.sum()
        b_lo, b_hi = g.boil_lo.sum(), g.boil_hi.sum()

        extra_orders_with = int(np.ceil(g["emerg_need"].sum() / p["ncap"]))
        extra_orders_without = int(np.ceil(g["emerg_need0"].sum() / p["ncap"]))
        orders_saved = max(0, extra_orders_without - extra_orders_with)

        spent_with_lo = extra_orders_with * cost_lo
        spent_with_hi = extra_orders_with * cost_hi
        spent_without_lo = extra_orders_without * cost_lo
        spent_without_hi = extra_orders_without * cost_hi

        rows.append(dict(
            rain_year=ry, rain_mm=round(g.rain.sum(), 1),
            blocked_days=int(g.blocked.sum()),
            days_conservation=int(cons.sum()), days_supplemental=int((g["mode"] == SUPP).sum()),
            days_not_used=int((g["mode"] == IDLE).sum()),
            harvest_L=round(g.harvest.sum()), overflow_L=round(g.overflow.sum()),
            net_retained_L=round(g.harvest.sum() - g.overflow.sum()),
            max_rain_tank_L=round(g.R.max()), rain_tank_L_start_of_year=round(g.R.iloc[0]),
            used_from_rain_tank_L=round(fR_all),
            of_which_conservation_L=round(fR_cons),
            of_which_supplemental_L=round(fR_all - fR_cons),
            extra_water_L_with_system=round(g["emerg_need"].sum()),
            extra_water_L_without_system=round(g["emerg_need0"].sum()),
            extra_truck_orders_with_system=extra_orders_with,
            extra_truck_orders_without_system=extra_orders_without,
            extra_truck_orders_saved=orders_saved,
            extra_spent_PEN_with_system_low=round(spent_with_lo, 1),
            extra_spent_PEN_with_system_high=round(spent_with_hi, 1),
            extra_spent_PEN_without_system_low=round(spent_without_lo, 1),
            extra_spent_PEN_without_system_high=round(spent_without_hi, 1),
            unmet_L_with_system=round(g.unmet.sum()), unmet_L_without_system=round(g.unmet0.sum()),
            unmet_L_blocked_days_with_system=round(g.unmet[cons].sum()),
            unmet_L_blocked_days_without_system=round(g.unmet0[cons].sum()),
            days_short_with_system=int((g.unmet > 0.5 * g.use).sum()),
            days_short_without_system=int((g.unmet0 > 0.5 * g.use).sum()),
            water_offset_PEN_low=round(orders_saved * cost_lo, 1),
            water_offset_PEN_high=round(orders_saved * cost_hi, 1),
            boiled_L_low=round(b_lo), boiled_L_high=round(b_hi),
            boil_energy_kWh_thermal_low=round(b_lo * bc["kwh_th"], 1),
            boil_energy_kWh_thermal_high=round(b_hi * bc["kwh_th"], 1),
            boil_LPG_kg_low=round(b_lo * bc["kg_lo"], 2),
            boil_LPG_kg_high=round(b_hi * bc["kg_hi"], 2),
            boil_offset_PEN_low=round(b_lo * bc["cost_lo"], 1),
            boil_offset_PEN_high=round(b_hi * bc["cost_hi"], 1),
            idle_tank_days=int((g["mode"] == IDLE).sum())))

    y = pd.DataFrame(rows)
    y["total_offset_PEN_low"] = y.water_offset_PEN_low + y.boil_offset_PEN_low
    y["total_offset_PEN_high"] = y.water_offset_PEN_high + y.boil_offset_PEN_high
    return y


def episodes(r, min_peak=100.0):
    """Each run of consecutive days with rain-tank water: how long the reserve survives."""
    has = (r.R > 0.5).values
    out, i, n = [], 0, len(has)
    while i < n:
        if has[i]:
            j = i
            while j + 1 < n and has[j + 1]:
                j += 1
            g = r.iloc[i:j + 1]
            if g.R.max() >= min_peak:
                out.append(dict(start=g.index[0].date(), end=g.index[-1].date(), days_reserve_lasted=len(g),
                                peak_L=round(g.R.max()), conservation_days_inside=int((g["mode"] == CONS).sum()),
                                litres_used=round(g.fromR.sum()), ended_by_record_end=(j == n - 1)))
            i = j + 1
        else:
            i += 1
    return pd.DataFrame(out)


def group_means(y, enso):
    cols = [
        "days_conservation", "days_supplemental", "days_not_used", "overflow_L", "used_from_rain_tank_L",
        "of_which_conservation_L",
        "extra_truck_orders_with_system", "extra_truck_orders_without_system", "extra_truck_orders_saved",
        "extra_spent_PEN_with_system_low", "extra_spent_PEN_with_system_high",
        "extra_spent_PEN_without_system_low", "extra_spent_PEN_without_system_high",
        "days_short_with_system", "days_short_without_system",
        "unmet_L_with_system", "unmet_L_without_system",
        "water_offset_PEN_low", "water_offset_PEN_high",
        "total_offset_PEN_low", "total_offset_PEN_high"
    ]
    e = y[y.rain_year.isin(enso)][cols].mean()
    nrm = y[~y.rain_year.isin(enso)][cols].mean()
    return e, nrm


# ------------------------------------------------------------------ 20-year projection
def project_20_years(y, enso, horizon=20, capex_lo=2700.0, capex_hi=2850.0, annual_om=30.0,
                     cycle=None, enso_project_years=None):
    """
    Project 20 years forward starting with an El Niño year in Year 1.
    Exports full cashflow columns (CapEx, O&M, gross savings, net cashflow, cumulative totals)
    ready for Excel financial analysis (payback period, NPV, IRR).
    """
    sorted_enso = sorted(enso)
    gaps = np.diff(sorted_enso) if len(sorted_enso) > 1 else np.array([6])
    recent_gap = int(gaps[-1]) if len(gaps) > 0 else 6
    predicted_cycle = int(cycle) if cycle else int(np.clip(recent_gap, 2, 7))
    explicit = set(enso_project_years) if enso_project_years else None

    e_mean = y[y.rain_year.isin(enso)].mean()
    n_mean = y[~y.rain_year.isin(enso)].mean()

    rows = []
    cum_spent_with_lo, cum_spent_with_hi = capex_lo, capex_hi
    cum_spent_without_lo, cum_spent_without_hi = 0.0, 0.0
    cum_water_off_lo, cum_water_off_hi = 0.0, 0.0
    cum_boil_off_lo, cum_boil_off_hi = 0.0, 0.0
    cum_saved_lo, cum_saved_hi = 0.0, 0.0
    cum_net_cf_lo, cum_net_cf_hi = -capex_hi, -capex_lo

    for yr in range(1, horizon + 1):
        is_enso = (yr in explicit) if explicit is not None else ((yr - 1) % predicted_cycle == 0)
        src = e_mean if is_enso else n_mean
        yr_type = "El Niño (Projected)" if is_enso else "Normal/Dry (Projected)"

        c_lo = capex_lo if yr == 1 else 0.0
        c_hi = capex_hi if yr == 1 else 0.0

        w_off_lo = round(src["water_offset_PEN_low"], 2)
        w_off_hi = round(src["water_offset_PEN_high"], 2)
        b_off_lo = round(src["boil_offset_PEN_low"], 2)
        b_off_hi = round(src["boil_offset_PEN_high"], 2)
        tot_off_lo = round(src["total_offset_PEN_low"], 2)
        tot_off_hi = round(src["total_offset_PEN_high"], 2)

        net_cf_lo = round(tot_off_lo - c_hi - annual_om, 2)
        net_cf_hi = round(tot_off_hi - c_lo - annual_om, 2)

        cum_spent_with_lo = round(cum_spent_with_lo + src["extra_spent_PEN_with_system_low"] + annual_om, 2)
        cum_spent_with_hi = round(cum_spent_with_hi + src["extra_spent_PEN_with_system_high"] + annual_om, 2)
        cum_spent_without_lo = round(cum_spent_without_lo + src["extra_spent_PEN_without_system_low"], 2)
        cum_spent_without_hi = round(cum_spent_without_hi + src["extra_spent_PEN_without_system_high"], 2)

        cum_water_off_lo = round(cum_water_off_lo + w_off_lo, 2)
        cum_water_off_hi = round(cum_water_off_hi + w_off_hi, 2)
        cum_boil_off_lo = round(cum_boil_off_lo + b_off_lo, 2)
        cum_boil_off_hi = round(cum_boil_off_hi + b_off_hi, 2)
        cum_saved_lo = round(cum_saved_lo + tot_off_lo, 2)
        cum_saved_hi = round(cum_saved_hi + tot_off_hi, 2)

        cum_net_cf_lo = round(cum_net_cf_lo + tot_off_lo - annual_om, 2)
        cum_net_cf_hi = round(cum_net_cf_hi + tot_off_hi - annual_om, 2)

        rows.append(dict(
            project_year=yr,
            year_type=yr_type,
            expected_rain_mm=round(src["rain_mm"], 1),
            expected_harvest_L=round(src["harvest_L"]),
            expected_retained_L=round(src["net_retained_L"]),
            expected_overflow_L=round(src["overflow_L"]),
            expected_used_rain_L=round(src["used_from_rain_tank_L"]),
            of_which_conservation_L=round(src["of_which_conservation_L"]),
            of_which_supplemental_L=round(src["of_which_supplemental_L"]),
            orders_with_system=round(src["extra_truck_orders_with_system"], 2),
            orders_without_system=round(src["extra_truck_orders_without_system"], 2),
            orders_saved=round(src["extra_truck_orders_saved"], 2),
            capex_PEN_low=c_lo,
            capex_PEN_high=c_hi,
            annual_om_PEN=annual_om,
            spent_with_PEN_low=round(src["extra_spent_PEN_with_system_low"], 2),
            spent_with_PEN_high=round(src["extra_spent_PEN_with_system_high"], 2),
            spent_without_PEN_low=round(src["extra_spent_PEN_without_system_low"], 2),
            spent_without_PEN_high=round(src["extra_spent_PEN_without_system_high"], 2),
            water_offset_PEN_low=w_off_lo,
            water_offset_PEN_high=w_off_hi,
            lpg_saved_kg_low=round(src["boil_LPG_kg_low"], 2),
            lpg_saved_kg_high=round(src["boil_LPG_kg_high"], 2),
            boil_offset_PEN_low=b_off_lo,
            boil_offset_PEN_high=b_off_hi,
            annual_offset_PEN_low=tot_off_lo,
            annual_offset_PEN_high=tot_off_hi,
            annual_net_cashflow_PEN_low=net_cf_lo,
            annual_net_cashflow_PEN_high=net_cf_hi,
            cumulative_spent_with_PEN_low=cum_spent_with_lo,
            cumulative_spent_with_PEN_high=cum_spent_with_hi,
            cumulative_spent_without_PEN_low=cum_spent_without_lo,
            cumulative_spent_without_PEN_high=cum_spent_without_hi,
            cumulative_water_offset_PEN_low=cum_water_off_lo,
            cumulative_water_offset_PEN_high=cum_water_off_hi,
            cumulative_boil_offset_PEN_low=cum_boil_off_lo,
            cumulative_boil_offset_PEN_high=cum_boil_off_hi,
            cumulative_offset_PEN_low=cum_saved_lo,
            cumulative_offset_PEN_high=cum_saved_hi,
            cumulative_net_cashflow_PEN_low=cum_net_cf_lo,
            cumulative_net_cashflow_PEN_high=cum_net_cf_hi,
        ))

    proj_df = pd.DataFrame(rows)
    meta = dict(
        historical_enso_years=sorted_enso,
        historical_mean_gap_yr=round(float(np.mean(gaps)), 1),
        recent_gap_yr=recent_gap,
        predicted_enso_cycle_yr=predicted_cycle,
        projected_enso_project_years=proj_df[proj_df.year_type.str.startswith("El Niño")].project_year.tolist()
    )
    return proj_df, meta


# ------------------------------------------------------------------ sensitivity tables
def sensitivity(series, enso, base):
    rows = []
    for trig1 in (5, 10, 20, 30):
        for lag in (0, 3, 7):
            for tank in (1100, 3800, 5000):
                p = dict(base, trig1=trig1, trig3=2 * trig1, lag=lag, tank=tank)
                y = yearly(simulate(series, p), p)
                e, nrm = group_means(y, enso)
                for name, m in (("el_nino_years", e), ("other_years", nrm)):
                    rows.append(dict(trigger_daily_mm=trig1, trigger_3day_mm=2 * trig1, lag_days=lag, rain_tank_L=tank,
                                     year_group=name, **{k: round(v, 1) for k, v in m.items()}))
    return pd.DataFrame(rows)


def demand_sensitivity(series, enso, base):
    """How household demand changes the modes and how long a full rain tank lasts."""
    rows, eps = [], []
    for use in (80, 120, 160, 200):
        for tank in (1100, 3800, 5000):
            p = dict(base, use_norm=float(use), tank=tank)
            r = simulate(series, p)
            y = yearly(r, p)
            e, nrm = group_means(y, enso)
            for name, m in (("el_nino_years", e), ("other_years", nrm)):
                rows.append(dict(use_norm_L_day=use, use_norm_L_person_day=use / p["people"], rain_tank_L=tank,
                                 year_group=name, **{k: round(v, 1) for k, v in m.items()}))
            ep = episodes(r, min_peak=0.9 * tank)
            ep.insert(0, "rain_tank_L", tank); ep.insert(0, "use_norm_L_day", use)
            eps.append(ep)
    return pd.DataFrame(rows), pd.concat(eps, ignore_index=True)


def policy_comparison(series, enso, base):
    rows = []
    for floor in (-1, 0, 1000, 2000, 3000):
        p = dict(base, reserve_floor=float(floor))
        y = yearly(simulate(series, p), p)
        for name, sel in (("el_nino_years", y.rain_year.isin(enso)), ("other_years", ~y.rain_year.isin(enso))):
            m = y[sel]
            rows.append(dict(rule="user rule (rain tank only when delivered tank empty)" if floor < 0
                             else f"draw rain tank down to {floor} L first", year_group=name,
                             rain_tank_L_start_of_year=round(m.rain_tank_L_start_of_year.mean()),
                             overflow_L=round(m.overflow_L.mean()), used_from_rain_tank_L=round(m.used_from_rain_tank_L.mean()),
                             of_which_conservation_L=round(m.of_which_conservation_L.mean()),
                             unmet_L_with_system=round(m.unmet_L_with_system.mean()),
                             days_short_with_system=round(m.days_short_with_system.mean(), 1),
                             offset_PEN_low=round(m.total_offset_PEN_low.mean()), offset_PEN_high=round(m.total_offset_PEN_high.mean())))
    return pd.DataFrame(rows)


def roof_tank_grid(series, enso, base, roofs=(20, 30, 40, 60, 80, 100), tanks=(1100, 2500, 3800, 5000), floor=-1.0):
    rows = []
    for roof in roofs:
        for tank in tanks:
            p = dict(base, area=float(roof), tank=float(tank), reserve_floor=floor)
            y = yearly(simulate(series, p), p)
            e, nrm = y[y.rain_year.isin(enso)], y[~y.rain_year.isin(enso)]
            rows.append(dict(roof_m2=roof, rain_tank_L=tank, reserve_floor_L=floor,
                             el_nino_harvest_L=round(e.harvest_L.mean()), el_nino_overflow_L=round(e.overflow_L.mean()),
                             el_nino_unmet_L_with_system=round(e.unmet_L_with_system.mean()),
                             el_nino_worst_year_unmet_L=int(e.unmet_L_with_system.max()),
                             el_nino_blocked_days_unmet_L_mean=round(e.unmet_L_blocked_days_with_system.mean()),
                             el_nino_blocked_days_unmet_L_worst_year=int(e.unmet_L_blocked_days_with_system.max()),
                             el_nino_blocked_days_unmet_L_without_system=round(e.unmet_L_blocked_days_without_system.mean()),
                             el_nino_days_short_with_system_mean=round(e.days_short_with_system.mean(), 1),
                             el_nino_unmet_L_without_system=round(e.unmet_L_without_system.mean()),
                             el_nino_offset_PEN_low=round(e.total_offset_PEN_low.mean()),
                             el_nino_offset_PEN_high=round(e.total_offset_PEN_high.mean()),
                             other_years_offset_PEN_low=round(nrm.total_offset_PEN_low.mean()),
                             other_years_offset_PEN_high=round(nrm.total_offset_PEN_high.mean())))
    return pd.DataFrame(rows)


def min_roof(series, enso, base, tanks=(1100, 2500, 3800, 5000), tol_L=100.0):
    """Smallest roof (5 m2 steps) for which no El Nino rain-year has more than tol_L of unmet demand with the system."""
    rows = []
    for tank in tanks:
        found = None
        for roof in range(5, 205, 5):
            p = dict(base, area=float(roof), tank=float(tank))
            y = yearly(simulate(series, p), p)
            e = y[y.rain_year.isin(enso)]
            if e.unmet_L_blocked_days_with_system.max() <= tol_L:
                found = roof
                break
        rows.append(dict(rain_tank_L=tank, min_roof_m2_blocked_day_unmet_le_100L_in_every_El_Nino_year=found))
    return pd.DataFrame(rows)


def roof_vs_demand(series, enso, base, roofs=(20, 30, 40, 60, 80, 100)):
    rows = []
    for use in (80, 120, 200):
        for roof in roofs:
            for floor in (-1.0, 1000.0):
                p = dict(base, area=float(roof), use_norm=float(use), reserve_floor=floor)
                y = yearly(simulate(series, p), p)
                e, n = y[y.rain_year.isin(enso)], y[~y.rain_year.isin(enso)]
                rows.append(dict(use_L_day=use, use_L_person_day=use / p["people"], roof_m2=roof, reserve_floor_L=floor,
                                 el_nino_overflow_L=round(e.overflow_L.mean()), el_nino_used_from_rain_tank_L=round(e.used_from_rain_tank_L.mean()),
                                 el_nino_offset_PEN_low=round(e.total_offset_PEN_low.mean()), el_nino_offset_PEN_high=round(e.total_offset_PEN_high.mean()),
                                 other_offset_PEN_low=round(n.total_offset_PEN_low.mean()), other_offset_PEN_high=round(n.total_offset_PEN_high.mean())))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures (return fig objects for PDF bundling)
def shade(ax, idx, flag, color, alpha=0.18):
    ax.fill_between(idx, 0, 1, where=flag, transform=ax.get_xaxis_transform(), color=color, alpha=alpha, lw=0, step="post")


def fig_roof_effect(d, out):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    b = d[(d.use_L_day == 80) & (d.reserve_floor_L < 0)]
    ax[0].plot(b.roof_m2, b.el_nino_overflow_L, marker="o")
    ax[0].set(title="Overflow in a mean El Niño rain-year vs roof area\n(3,800 L rain tank, 20 L/person/day)", xlabel="Roof area (m²)", ylabel="Overflow (L per rain-year)")
    cols = {80: "tab:blue", 120: "tab:orange", 200: "tab:green"}
    for use, c in cols.items():
        for floor, ls in ((-1.0, "-"), (1000.0, "--")):
            g = d[(d.use_L_day == use) & (d.reserve_floor_L == floor)]
            lab = f"{use/4:.0f} L/person/day, " + ("user rule" if floor < 0 else "draw to 1,000 L floor")
            ax[1].plot(g.roof_m2, g.el_nino_offset_PEN_low, color=c, ls=ls, marker="o", ms=3, label=lab + " (low price)")
    ax[1].set(title="Money offset in a mean El Niño rain-year vs roof area (S/, low-price bound)", xlabel="Roof area (m²)", ylabel="S/ per rain-year")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig6_roof_size_effect.png", dpi=170)
    return fig


def fig_roof_tank(grid, out):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    for a, col, title in ((ax[0], "el_nino_blocked_days_unmet_L_worst_year", "Worst El Niño rain-year: unmet demand on blocked-road days (L)\n(lower is better)"),
                          (ax[1], "el_nino_offset_PEN_low", "Money offset, mean El Niño rain-year (S/, low price)\n(higher is better)")):
        pv = grid.pivot(index="roof_m2", columns="rain_tank_L", values=col)
        im = a.imshow(pv.values, aspect="auto", cmap="viridis_r" if "unmet" in col else "viridis")
        a.set_xticks(range(pv.shape[1])); a.set_xticklabels([f"{c:,}" for c in pv.columns])
        a.set_yticks(range(pv.shape[0])); a.set_yticklabels(pv.index)
        a.set_xlabel("Rain tank (L)"); a.set_ylabel("Roof area (m²)"); a.set_title(title, fontsize=10)
        for i in range(pv.shape[0]):
            for j in range(pv.shape[1]):
                a.text(j, i, f"{pv.values[i, j]:,.0f}", ha="center", va="center", color="white", fontsize=9)
        fig.colorbar(im, ax=a, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out / "fig6_roof_vs_tank.png", dpi=170)
    return fig


def fig_selected_years(r, years, p, labels, out):
    fig, axes = plt.subplots(3, 2, figsize=(14, 11))
    for ax, y in zip(axes.ravel(), years):
        g = r[r.ry == y]
        net_retained = g.harvest.sum() - g.overflow.sum()
        ax.stackplot(g.index, g.R, g.N, labels=["Rain tank", "Delivered tank (max 1,100 L)"],
                     colors=["tab:blue", "tab:orange"], alpha=0.85)
        shade(ax, g.index, g["mode"].values == CONS, "red")
        ax.set_ylim(0, p["ncap"] + p["tank"] + 100)
        ax2 = ax.twinx()
        ax2.bar(g.index, g.rain, width=1.0, color="black", alpha=0.55)
        ax2.set_ylim(max(g.rain.max() * 3, 5), 0)
        ax2.set_ylabel("Rain (mm/day, inverted)")
        ax.set_title(f"Rain-year {y}: {labels.get(y, '')} - {g.rain.sum():,.0f} mm | "
                     f"Retained: {net_retained:,.0f} L | {int((g['mode'] == CONS).sum())} cons. days",
                     fontsize=9.5)
        ax.set_ylabel("Total water in tanks (L)")
    h, l = axes[0, 0].get_legend_handles_labels()
    h.append(Patch(color="red", alpha=0.18)); l.append("Conservation mode (trucks blocked)")
    fig.legend(h, l, loc="lower center", ncol=3)
    fig.suptitle(f"Total household water by day (rain tank {p['tank']:g} L; blocked if rain >= {p['trig1']:g} mm/day or "
                 f"{p['trig3']:g} mm/3 days, +{p['lag']} days)", y=0.995)
    fig.tight_layout(rect=(0, 0.03, 1, 0.98))
    fig.savefig(out / "fig1_total_water_selected_years.png", dpi=170)
    return fig


def fig_longrun(r, p, out):
    fig, ax = plt.subplots(figsize=(14, 4))
    net_retained = r.harvest.sum() - r.overflow.sum()
    ax.plot(r.index, r.R, lw=0.8, color="tab:blue")
    shade(ax, r.index, r["mode"].values == CONS, "red", 0.35)
    ax.set(ylim=(0, p["tank"] * 1.02), ylabel="Rain tank (L)",
           title=f"Rain-tank volume 1981-2025 (Total Retained: {net_retained:,.0f} L | red = conservation mode)")
    fig.tight_layout()
    fig.savefig(out / "fig2_rain_tank_longrun.png", dpi=170)
    return fig


def fig_modes_by_year(y, enso, out):
    fig, ax = plt.subplots(figsize=(14, 4.5))
    x = y.rain_year.astype(str)
    ax.bar(x, y.days_conservation, label="Conservation", color="tab:red")
    ax.bar(x, y.days_supplemental, bottom=y.days_conservation, label="Supplemental", color="tab:green")
    ax.bar(x, y.days_not_used, bottom=y.days_conservation + y.days_supplemental, label="Not used", color="lightgrey")
    ax.set(ylabel="Days in mode", title="Operating mode by rain-year (Sep-Aug); El Niño list in red labels")
    ax.tick_params(axis="x", rotation=90)
    for t in ax.get_xticklabels():
        if int(t.get_text()) in enso:
            t.set_color("red")
    ax.legend(ncol=3, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "fig3_mode_days_by_year.png", dpi=170)
    return fig


def fig_with_without(y, enso, out):
    s = y[y.rain_year.isin(enso)]
    x = np.arange(len(s))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - 0.2, s.days_short_without_system, 0.4, label="Without rain system", color="tab:red")
    ax.bar(x + 0.2, s.days_short_with_system, 0.4, label="With rain system", color="tab:blue")
    ax.set_xticks(x); ax.set_xticklabels(s.rain_year.astype(str))
    ax.set(ylabel="Days with >= half of demand unmet", title="Days with serious water shortfall, El Niño rain-years")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig4_unmet_days_with_vs_without.png", dpi=170)
    return fig


def fig_conditions(series, base, years, out):
    fig, axes = plt.subplots(2, len(years), figsize=(5 * len(years), 7), sharey="row")
    r_base = simulate(series, base)
    for j, y in enumerate(years):
        g_base = r_base[r_base.ry == y]
        base_retained = g_base.harvest.sum() - g_base.overflow.sum()

        for tank in (1100, 3800, 5000, 10000):
            r = simulate(series, dict(base, tank=tank))
            g = r[r.ry == y]
            axes[0, j].plot(g.index, g.R, label=f"{tank:,} L tank")
        axes[0, j].set_title(f"{y}: tank size (Base Retained: {base_retained:,.0f} L)", fontsize=9.5)

        for t1 in (5, 10, 20):
            r = simulate(series, dict(base, trig1=t1, trig3=2 * t1))
            g = r[r.ry == y]
            axes[1, j].plot(g.index, g.R + g.N, label=f"blocked at >= {t1} mm/day")
        axes[1, j].set_title(f"{y}: road-blocking (Base Retained: {base_retained:,.0f} L)", fontsize=9.5)

        for a in axes[:, j]:
            a.tick_params(axis="x", rotation=45)
    axes[0, 0].set_ylabel("Rain tank (L)"); axes[1, 0].set_ylabel("Total water in tanks (L)")
    axes[0, 0].legend(); axes[1, 0].legend()
    fig.tight_layout()
    fig.savefig(out / "fig5_conditions_comparison.png", dpi=170)
    return fig


def fig_average_rainfall_comparison(y, enso, out):
    """Bar graph comparing average annual rainfall (mm) in El Niño vs Other years."""
    el_nino_data = y[y.rain_year.isin(enso)]
    other_data = y[~y.rain_year.isin(enso)]

    means = {
        "El Niño Years": el_nino_data.rain_mm.mean(),
        "Other Years": other_data.rain_mm.mean()
    }

    fig, ax = plt.subplots(figsize=(6, 4.5))
    bars = ax.bar(means.keys(), means.values(), color=["tab:red", "tab:blue"], width=0.5)

    for bar in bars:
        height = bar.get_height()
        ax.annotate(f"{height:,.1f} mm",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set(ylabel="Average Rainfall (mm)",
           title="Mean Annual Rainfall: El Niño vs. Other Years")
    ax.set_ylim(0, max(means.values()) * 1.25)

    fig.tight_layout()
    fig.savefig(out / "fig_average_rainfall_comparison.png", dpi=170)
    return fig


def fig_average_vs_el_nino_tanks(r, y, enso, p, out):
    """Plot daily tank levels comparing a representative El Niño year vs a typical average year."""
    en_year = 1998 if 1998 in y.rain_year.values else int(y[y.rain_year.isin(enso)].rain_year.iloc[0])

    other_years = y[~y.rain_year.isin(enso)]
    target_rain = other_years.rain_mm.mean()
    avg_year = int(other_years.iloc[(other_years.rain_mm - target_rain).abs().argsort()[:1]].rain_year.values[0])

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharey=True)

    pairs = [(axes[0], en_year, f"Representative El Niño Rain-Year ({en_year})"),
             (axes[1], avg_year, f"Representative Typical Non-El Niño Rain-Year ({avg_year})")]

    for ax, year, title_text in pairs:
        g = r[r.ry == year]
        if g.empty:
            continue
        net_retained = g.harvest.sum() - g.overflow.sum()
        ax.stackplot(g.index, g.R, g.N, labels=["Rain tank", "Delivered tank (max 1,100 L)"],
                     colors=["tab:blue", "tab:orange"], alpha=0.85)
        shade(ax, g.index, g["mode"].values == CONS, "red")
        ax.set_ylim(0, p["ncap"] + p["tank"] + 100)

        ax2 = ax.twinx()
        ax2.bar(g.index, g.rain, width=1.0, color="black", alpha=0.55)
        ax2.set_ylim(max(g.rain.max() * 3, 5), 0)
        ax2.set_ylabel("Rain (mm/day, inverted)")

        ax.set_title(f"{title_text} - Rain: {g.rain.sum():,.0f} mm | "
                     f"Retained: {net_retained:,.0f} L | Cons. Days: {int((g['mode'] == CONS).sum())}")
        ax.set_ylabel("Total water in tanks (L)")

    h, l = axes[0].get_legend_handles_labels()
    h.append(Patch(color="red", alpha=0.18)); l.append("Conservation mode (trucks blocked)")
    fig.legend(h, l, loc="lower center", ncol=3)

    fig.suptitle(f"Comparison of Daily Water Levels: El Niño vs Typical Year (Tank: {p['tank']:g} L)", y=0.98)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(out / "average_water_harvested.png", dpi=170)
    return fig


def fig_additional_deliveries(r, y, enso, p, out):
    """Plot daily tank levels and mark emergency truck orders with vertical lines for a representative average year."""
    other_years = y[~y.rain_year.isin(enso)]
    target_rain = other_years.rain_mm.mean()
    avg_year = int(other_years.iloc[(other_years.rain_mm - target_rain).abs().argsort()[:1]].rain_year.values[0])

    g = r[r.ry == avg_year]
    if g.empty:
        return None

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True, sharey=True)

    # Panel 1: WITHOUT SYSTEM
    axes[0].plot(g.index, g.N0, label="Delivered Tank (No Rain System)", color="tab:gray", lw=1.5)
    extra_days0 = g.index[g.extra_truck0 > 0]
    for idx_d, day in enumerate(extra_days0):
        axes[0].axvline(day, color="red", linestyle="--", lw=1.3, alpha=0.85,
                        label="Extra Truck Order (1,100 L @ S/ 50-70)" if idx_d == 0 else "")
    axes[0].set_title(f"Without Rain System (Typical Rain-Year {avg_year} | Rain: {g.rain.sum():,.1f} mm) — Extra Deliveries: {len(extra_days0)}")
    axes[0].set_ylabel("Delivered Tank Volume (L)")
    axes[0].legend(loc="upper right")

    # Panel 2: WITH RAIN SYSTEM
    axes[1].stackplot(g.index, g.R, g.N, labels=["Rain Tank", "Delivered Tank"], colors=["tab:blue", "tab:orange"], alpha=0.85)
    extra_days = g.index[g.extra_truck > 0]
    for idx_d, day in enumerate(extra_days):
        axes[1].axvline(day, color="purple", linestyle="--", lw=1.5, alpha=0.9,
                        label="Extra Truck Order With System (1,100 L)" if idx_d == 0 else "")
    axes[1].set_title(f"With Rain System (Typical Rain-Year {avg_year}) — Extra Deliveries: {len(extra_days)} "
                      f"(Saved: {max(0, len(extra_days0) - len(extra_days))} orders)")
    axes[1].set_ylabel("Total Water in Tanks (L)")
    axes[1].legend(loc="upper right")

    fig.suptitle(f"Additional Paid Water Deliveries: With vs. Without Rain System (Representative Year {avg_year})", y=0.96)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / "fig_additional_deliveries_comparison.png", dpi=170)
    return fig


def fig_longterm_annual_summary(y, enso, out):
    """Plot annual extra truck orders saved from 1981 to 2025, highlighting El Niño years."""
    fig, ax = plt.subplots(figsize=(14, 5))

    years = y.rain_year.values
    saved = y.extra_truck_orders_saved.values
    colors = ["crimson" if ry in enso else "tab:blue" for ry in years]

    ax.bar(years, saved, color=colors, width=0.8, alpha=0.85)
    legend_elements = [
        Patch(facecolor="crimson", label="El Niño Rain-Year"),
        Patch(facecolor="tab:blue", label="Normal / Dry Rain-Year")
    ]
    ax.legend(handles=legend_elements, loc="upper left")

    ax.set_title("Long-Term Simulation Summary (1981–2025): Annual Emergency Truck Orders Saved", fontsize=12, pad=10)
    ax.set_xlabel("Rain-Year (Sept 1 - Aug 31)")
    ax.set_ylabel("Extra Truck Orders Saved (1,100 L)")
    ax.set_xlim(years[0] - 1, years[-1] + 1)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(out / "fig_longterm_orders_saved_timeline.png", dpi=170)
    return fig


def fig_20yr_projection(proj_df, meta, out):
    """Plot 20-year forward projection with separate panels for:
       1. Annual Offset (PEN)
       2. Cumulative Extra Truck Spending (With vs. Without System)
       3. Cumulative Total Money Saved (Green curve separated onto its own axes)
    """
    fig, axes = plt.subplots(3, 1, figsize=(13, 11.5), sharex=True)

    yrs = proj_df["project_year"].values
    is_en = proj_df["year_type"].str.startswith("El Niño").values
    colors = ["crimson" if flag else "tab:blue" for flag in is_en]

    # Panel 1: Annual Offset (PEN Low-High midpoint with range error bars)
    mid_offset = 0.5 * (proj_df["annual_offset_PEN_low"] + proj_df["annual_offset_PEN_high"])
    err_offset = 0.5 * (proj_df["annual_offset_PEN_high"] - proj_df["annual_offset_PEN_low"])
    axes[0].bar(yrs, mid_offset, yerr=err_offset, capsize=3, color=colors, alpha=0.85)
    axes[0].set_ylabel("Annual Offset (S/ PEN)")
    axes[0].set_title(
        f"20-Year Forward Projection (El Niño in Year 1, recurring every {meta['predicted_enso_cycle_yr']} yrs)\n"
        f"Panel 1: Annual Household Money Offset (Avoided Trucks + LPG Boiling Savings)"
    )
    axes[0].legend(handles=[
        Patch(facecolor="crimson", label="Projected El Niño Year"),
        Patch(facecolor="tab:blue", label="Projected Normal/Dry Year")
    ], loc="upper right")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    # Panel 2: Cumulative Extra Truck Spending (With System vs Without System ONLY)
    axes[1].fill_between(yrs, proj_df["cumulative_spent_without_PEN_low"], proj_df["cumulative_spent_without_PEN_high"],
                         color="tab:red", alpha=0.22, label="Cumulative Extra Truck Spend WITHOUT System (S/ 50–70 range)")
    axes[1].plot(yrs, 0.5 * (proj_df["cumulative_spent_without_PEN_low"] + proj_df["cumulative_spent_without_PEN_high"]),
                 color="tab:red", lw=2, marker="o", ms=4)

    axes[1].fill_between(yrs, proj_df["cumulative_spent_with_PEN_low"], proj_df["cumulative_spent_with_PEN_high"],
                         color="tab:orange", alpha=0.22, label="Cumulative Spend WITH System (CapEx + O&M + Extra Trucks)")
    axes[1].plot(yrs, 0.5 * (proj_df["cumulative_spent_with_PEN_low"] + proj_df["cumulative_spent_with_PEN_high"]),
                 color="tab:orange", lw=2, marker="s", ms=4)

    axes[1].set_ylabel("Cumulative Expenditure (S/ PEN)")
    axes[1].set_title("Panel 2: Cumulative Household Expenditure — With System vs. Without System")
    axes[1].legend(loc="upper left", fontsize=8.5)
    axes[1].grid(True, linestyle="--", alpha=0.4)

    # Panel 3: Dedicated Graph for Cumulative Total Money Saved (Green)
    axes[2].fill_between(yrs, proj_df["cumulative_offset_PEN_low"], proj_df["cumulative_offset_PEN_high"],
                         color="tab:green", alpha=0.25, label="Cumulative Gross Money Saved Range (Low–High Bound)")
    axes[2].plot(yrs, 0.5 * (proj_df["cumulative_offset_PEN_low"] + proj_df["cumulative_offset_PEN_high"]),
                 color="tab:green", lw=2.4, marker="^", ms=5, label="Cumulative Gross Money Saved (Midpoint)")

    # Annotate final Year 20 savings range
    end_lo = proj_df["cumulative_offset_PEN_low"].iloc[-1]
    end_hi = proj_df["cumulative_offset_PEN_high"].iloc[-1]
    axes[2].annotate(f"Yr 20 Total Saved:\nS/ {end_lo:,.0f} – {end_hi:,.0f}",
                     xy=(yrs[-1], 0.5 * (end_lo + end_hi)),
                     xytext=(-95, -25), textcoords="offset points",
                     fontsize=9, fontweight="bold", color="darkgreen",
                     bbox=dict(boxstyle="round,pad=0.3", fc="honeydew", ec="tab:green", lw=1))

    axes[2].set_xticks(yrs)
    axes[2].set_xlabel("Project Year (Year 1 = Implementation + El Niño)")
    axes[2].set_ylabel("Cumulative Savings (S/ PEN)")
    axes[2].set_title("Panel 3: Cumulative Total Money Saved Over 20 Years (Water + LPG Offset)")
    axes[2].legend(loc="upper left", fontsize=8.5)
    axes[2].grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out / "fig_20yr_projection.png", dpi=170)
    return fig


def average_water_collected(y, enso, p):
    """Mean water collected per rain-year: El Niño vs other vs all years."""
    K = p["area"] * p["coef"]
    rows = []
    for name, sel in (("El Niño years", y.rain_year.isin(enso)),
                      ("Other years", ~y.rain_year.isin(enso)),
                      ("All years", y.rain_year.notna())):
        g = y[sel]
        theo = g.rain_mm.mean() * K
        harv = g.harvest_L.mean()
        rows.append(dict(
            group=name, n_years=len(g),
            mean_rain_mm=g.rain_mm.mean(), median_rain_mm=g.rain_mm.median(),
            theoretical_L=theo,
            harvested_L=harv,
            first_flush_and_small_rain_loss_pct=100 * (1 - harv / theo) if theo else np.nan,
            overflow_L=g.overflow_L.mean(),
            retained_L=harv - g.overflow_L.mean(),
            used_from_rain_tank_L=g.used_from_rain_tank_L.mean(),
            harvested_L_per_day_avg=harv / 365,
            harvested_in_tank_volumes=harv / p["tank"]))
    return pd.DataFrame(rows).set_index("group")


def fig_average_water_collected(tab, p, out):
    """Grouped bars: theoretical vs harvested vs retained water per rain-year."""
    labels = ["Theoretical\n(P x A x C)", "Harvested\n(after first flush)", "Retained in tank\n(harvest - overflow)"]
    cols = ["theoretical_L", "harvested_L", "retained_L"]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(labels)); w = 0.38
    for k, (grp, c) in enumerate((("El Niño years", "tab:red"), ("Other years", "tab:blue"))):
        vals = [tab.loc[grp, col] for col in cols]
        bars = ax.bar(x + (k - 0.5) * w, vals, w, color=c, label=grp)
        for b in bars:
            ax.annotate(f"{b.get_height():,.0f} L", (b.get_x() + b.get_width() / 2, b.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set(ylabel="Water per rain-year (L)",
           title=f"Average water collected per rain-year (roof {p['area']:g} m², C={p['coef']:g}, tank {p['tank']:g} L)")
    ax.set_ylim(0, tab.theoretical_L.max() * 1.15); ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig_average_water_collected.png", dpi=170)
    return fig


MONTH_ORDER = [9, 10, 11, 12, 1, 2, 3, 4, 5, 6, 7, 8]  # rain-year order (Sep -> Aug)
MONTH_LABELS = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
                7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"}


def monthly_rain_by_group(series, y, enso):
    """Average rainfall per calendar month (mm) in El Nino vs normal rain-years.

    Uses the same complete rain-years (Sep-Aug) and the same El Nino list as every other
    table, so the groups match the rest of the report. For each rain-year the daily
    values are summed into monthly totals; those totals are then averaged across the
    years in each group.
    """
    d = series.to_frame("mm")
    d["ry"] = rain_year(d.index)
    d["month"] = d.index.month
    d = d[d.ry.isin(y.rain_year)]
    m = d.groupby(["ry", "month"]).mm.sum().unstack("month")[MONTH_ORDER]
    is_en = m.index.isin(enso)
    tab = pd.DataFrame({
        "month": [MONTH_LABELS[k] for k in MONTH_ORDER],
        "el_nino_mean_mm": m[is_en].mean().values,
        "normal_mean_mm": m[~is_en].mean().values,
        "el_nino_std_mm": m[is_en].std(ddof=0).values,
        "normal_std_mm": m[~is_en].std(ddof=0).values,
    })
    tab["ratio_el_nino_to_normal"] = tab.el_nino_mean_mm / tab.normal_mean_mm.replace(0, np.nan)
    tab.attrs["n_el_nino"] = int(is_en.sum())
    tab.attrs["n_normal"] = int((~is_en).sum())
    return tab


def _label_bars(ax, bars):
    for b in bars:
        ax.annotate(f"{b.get_height():,.1f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)


def fig_monthly_rainfall(tab, out):
    """Two bar graphs (El Nino years / normal years), one bar per month, shared y-axis."""
    ne, nn = tab.attrs.get("n_el_nino", "?"), tab.attrs.get("n_normal", "?")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    for ax, col, color, title in ((axes[0], "el_nino_mean_mm", "tab:red", f"El Niño rain-years (n = {ne})"),
                                  (axes[1], "normal_mean_mm", "tab:blue", f"Normal rain-years (n = {nn})")):
        _label_bars(ax, ax.bar(tab.month, tab[col], color=color, alpha=0.85))
        ax.set(title=title, xlabel="Month (rain-year runs Sep \u2192 Aug)")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].set_ylabel("Average rainfall per month (mm)")
    top = max(tab.el_nino_mean_mm.max(), tab.normal_mean_mm.max())
    axes[0].set_ylim(0, top * 1.15)
    fig.suptitle("Average monthly rainfall: El Niño vs normal years", y=0.995)
    fig.tight_layout()
    fig.savefig(out / "fig_monthly_rainfall_el_nino_vs_normal.png", dpi=170)
    return fig


def fig_monthly_rainfall_grouped(tab, out):
    """Same data, side-by-side bars per month so the two groups can be compared directly."""
    x = np.arange(len(tab)); w = 0.4
    fig, ax = plt.subplots(figsize=(13, 4.8))
    _label_bars(ax, ax.bar(x - w / 2, tab.el_nino_mean_mm, w, color="tab:red", alpha=0.85, label="El Niño years"))
    _label_bars(ax, ax.bar(x + w / 2, tab.normal_mean_mm, w, color="tab:blue", alpha=0.85, label="Normal years"))
    ax.set_xticks(x); ax.set_xticklabels(tab.month)
    ax.set(ylabel="Average rainfall per month (mm)", xlabel="Month (rain-year runs Sep \u2192 Aug)",
           title="Average monthly rainfall, El Niño vs normal years (side by side)")
    ax.grid(axis="y", linestyle="--", alpha=0.4); ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig_monthly_rainfall_grouped.png", dpi=170)
    return fig


def monthly_tank_levels(r, y, enso):
    """Month-by-month average tank levels (L) over the historical years of each group.

    For every historical rain-year the daily levels are averaged within each month; those
    monthly values are then averaged across the years of the group (El Nino / normal).
    Also returns the lowest and highest year-average for each month (spread across years).
    """
    d = r[r.ry.isin(y.rain_year)].copy()
    d["month"] = d.index.month
    d["total"] = d.R + d.N
    out = {}
    for name, flag in (("el_nino", True), ("normal", False)):
        g = d[d.ry.isin(enso) == flag]
        per_year = g.groupby(["ry", "month"]).agg(R=("R", "mean"), N=("N", "mean"),
                                                  total=("total", "mean"), rain=("rain", "sum"))
        by_m = per_year.groupby("month")
        t = pd.DataFrame({"R_mean_L": by_m.R.mean(), "N_mean_L": by_m.N.mean(),
                          "total_mean_L": by_m.total.mean(), "total_min_L": by_m.total.min(),
                          "total_max_L": by_m.total.max(), "rain_mean_mm": by_m.rain.mean()}).reindex(MONTH_ORDER)
        t.insert(0, "month", [MONTH_LABELS[k] for k in MONTH_ORDER])
        t.attrs["n_years"] = int(g.ry.nunique())
        out[name] = t.reset_index(drop=True)
    return out


def fig_projection_monthly_tank_levels(mt, meta, p, out):
    """Average tank levels by month for the projected wet (El Nino) and normal/dry project years."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 8.5), sharey=True)
    en_yrs = meta.get("projected_enso_project_years", [])
    panels = ((axes[0], mt["el_nino"], f"Projected WET (El Niño) project years {en_yrs}"),
              (axes[1], mt["normal"], "Projected NORMAL / DRY project years"))
    for ax, t, title in panels:
        x = np.arange(len(t))
        ax.bar(x, t.R_mean_L, color="tab:blue", alpha=0.85, label="Rain tank (mean)")
        ax.bar(x, t.N_mean_L, bottom=t.R_mean_L, color="tab:orange", alpha=0.85, label="Delivered tank (mean)")
        ax.errorbar(x, t.total_mean_L, yerr=[t.total_mean_L - t.total_min_L, t.total_max_L - t.total_mean_L],
                    fmt="none", ecolor="black", capsize=3, lw=1, label="Lowest-highest historical year")
        ax.set_xticks(x); ax.set_xticklabels(t.month)
        ax.set_ylim(0, p["ncap"] + p["tank"] + 100)
        ax.set_ylabel("Average total water in tanks (L)")
        ax2 = ax.twinx()
        ax2.plot(x, t.rain_mean_mm, color="black", marker="o", ms=4, lw=1.2, label="Monthly rain (mm, right axis, inverted)")
        ax2.set_ylim(max(t.rain_mean_mm.max() * 2.5, 5), 0)
        ax2.set_ylabel("Rain (mm/month, inverted)")
        ax.set_title(f"{title} - average of {t.attrs['n_years']} historical rain-years", fontsize=10.5)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = axes[0].figure.axes[2].get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="lower center", ncol=4, fontsize=8.5)
    fig.suptitle(f"Month-by-month tank levels for the 20-year projection (rain tank {p['tank']:g} L, "
                 f"roof {p['area']:g} m2; month order Sep-Aug)", y=0.995)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(out / "fig_projection_monthly_tank_levels.png", dpi=170)
    return fig


def export_excel_projection(proj_df, out):
    """Excel-ready CSV: per project year, water collected, truck deliveries saved and CASH saved.

    Cash saved = avoided truck deliveries + avoided LPG for boiling only. No CapEx, O&M or
    cumulative columns, so the investment side can be done separately in Excel.
    """
    x = pd.DataFrame({
        "project_year": proj_df.project_year,
        "year_type": proj_df.year_type,
        "rain_mm": proj_df.expected_rain_mm,
        "water_collected_L": proj_df.expected_harvest_L,
        "water_retained_in_tank_L": proj_df.expected_retained_L,
        "water_used_from_rain_tank_L": proj_df.expected_used_rain_L,
        "truck_deliveries_saved": proj_df.orders_saved,
        "cash_saved_trucks_PEN_low": proj_df.water_offset_PEN_low,
        "cash_saved_trucks_PEN_high": proj_df.water_offset_PEN_high,
        "cash_saved_heating_PEN_low": proj_df.boil_offset_PEN_low,
        "cash_saved_heating_PEN_high": proj_df.boil_offset_PEN_high,
        "cash_saved_total_PEN_low": proj_df.annual_offset_PEN_low,
        "cash_saved_total_PEN_high": proj_df.annual_offset_PEN_high,
    })
    x["cash_saved_total_PEN_mid"] = ((x.cash_saved_total_PEN_low + x.cash_saved_total_PEN_high) / 2).round(2)
    x.to_csv(out / "excel_projection_cash_saved.csv", index=False)
    return x


DAY_TICKS = [0, 30, 61, 91, 122, 153, 181, 212, 242, 273, 303, 334]   # Sep 1 ... Aug 1 (non-leap)
DAY_LABELS = ["Sep", "Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug"]


def typical_daily_levels(r, y, enso):
    """Day-by-day 'typical' tank levels for the projected El Nino and normal years.

    Each historical rain-year is lined up by day (day 0 = 1 Sep). The daily rain-tank (R),
    delivered-tank (N) and rain values are averaged across the years of each group, the same
    way the projection averages yearly results. Also returns one REAL historical year per
    group (the one whose yearly rain is closest to the group mean) as a realistic example.
    """
    d = r[r.ry.isin(y.rain_year)].copy()
    start = pd.to_datetime((d.ry - 1).astype(int).astype(str) + "-09-01").values
    d["day"] = ((d.index.values - start) / np.timedelta64(1, "D")).astype(int)
    d = d[d.day < 365]
    d["total"] = d.R + d.N
    yr_rain = y.set_index("rain_year").rain_mm
    out = {}
    for name, flag in (("el_nino", True), ("normal", False)):
        g = d[d.ry.isin(enso) == flag]
        yrs = g.ry.unique()
        rep = (yr_rain.loc[yrs] - yr_rain.loc[yrs].mean()).abs().idxmin()
        m = g.groupby("day")[["R", "N", "total", "rain"]].mean()
        m["typical_real_year_total"] = g[g.ry == rep].set_index("day")["total"]
        m = m.reset_index()
        m.attrs["rep_year"] = int(rep)
        m.attrs["n_years"] = int(len(yrs))
        out[name] = m
    return out


def fig_projection_daily_tank_levels(dl, meta, p, out):
    """Day-by-day tank levels for the projected wet (El Nino) year and normal/dry year."""
    fig, axes = plt.subplots(2, 1, figsize=(13, 8.5), sharey=True)
    en_yrs = meta.get("projected_enso_project_years", [])
    panels = ((axes[0], dl["el_nino"], f"Projected WET (El Niño) year - project years {en_yrs}"),
              (axes[1], dl["normal"], "Projected NORMAL / DRY year - all other project years"))
    for ax, t, title in panels:
        ax.stackplot(t.day, t.R, t.N, colors=["tab:blue", "tab:orange"], alpha=0.85,
                     labels=["Rain tank (average of group)", "Delivered tank (average of group)"])
        ax.plot(t.day, t.typical_real_year_total, color="black", ls="--", lw=1.2,
                label=f"Real example year: {t.attrs['rep_year']} (total)")
        ax.set_xlim(0, 364)
        ax.set_xticks(DAY_TICKS); ax.set_xticklabels(DAY_LABELS)
        ax.set_ylim(0, p["ncap"] + p["tank"] + 100)
        ax.set_ylabel("Water in tanks (L)")
        ax2 = ax.twinx()
        ax2.bar(t.day, t.rain, width=1.0, color="gray", alpha=0.6, label="Average daily rain (mm, right axis, inverted)")
        ax2.set_ylim(max(t.rain.max() * 3, 1), 0)
        ax2.set_ylabel("Rain (mm/day, inverted)")
        ax.set_title(f"{title} - average of {t.attrs['n_years']} historical rain-years", fontsize=10.5)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = axes[0].figure.axes[2].get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="lower center", ncol=4, fontsize=8.5)
    fig.suptitle(f"Day-by-day tank levels for the projected typical years (rain tank {p['tank']:g} L, "
                 f"roof {p['area']:g} m2; day 0 = 1 Sep)", y=0.995)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(out / "fig_projection_daily_tank_levels.png", dpi=170)
    return fig


def build_summary_pdf(out_pdf_path, summary_text, figures, lines_per_page=62):
    """Combine text summary pages + all generated matplotlib figures into one multi-page PDF."""
    lines = summary_text.splitlines()
    chunks = [lines[i:i + lines_per_page] for i in range(0, max(len(lines), 1), lines_per_page)]
    with PdfPages(out_pdf_path) as pdf:
        # Text summary (paginated so long reports are not cut off)
        for k, chunk in enumerate(chunks):
            fig_txt = plt.figure(figsize=(11, 8.5))
            ax = fig_txt.add_subplot(111)
            ax.axis("off")
            title = "Lobitos Rainwater Harvesting Simulation — Complete Summary Report"
            if len(chunks) > 1:
                title += f" (page {k + 1}/{len(chunks)})"
            ax.text(0.02, 0.98, title, fontsize=13, fontweight="bold", va="top", family="monospace")
            ax.text(0.02, 0.93, "\n".join(chunk), fontsize=7.5, va="top", family="monospace")
            pdf.savefig(fig_txt)
            plt.close(fig_txt)

        # Subsequent pages: All generated figures
        for fig in figures:
            if fig is not None:
                pdf.savefig(fig)
                plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--daily", required=True)
    ap.add_argument("--enso-years", type=int, nargs="+", default=ENSO_DEFAULT)
    ap.add_argument("--outdir", default="lobitos_outputs/modes")
    ap.add_argument("--enso-cycle", type=int, default=None,
                    help="Projection: El Nino every N years starting in project year 1 (e.g. 7)")
    ap.add_argument("--enso-project-years", type=int, nargs="+", default=None,
                    help="Projection: exact project years that are El Nino (e.g. 1 8 15); overrides --enso-cycle")
    for k, v in make_params().items():
        if isinstance(v, bool):
            continue
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    ap.add_argument("--allow-tank-transfer", dest="allow_tank_transfer", action="store_true", default=True)
    ap.add_argument("--no-allow-tank-transfer", dest="allow_tank_transfer", action="store_false")
    a = ap.parse_args()
    p = make_params(**{k: getattr(a, k) for k in make_params()})
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)

    log_buf = io.StringIO()
    def log(msg=""):
        print(msg)
        log_buf.write(msg + "\n")

    s = load_daily(a.daily)
    log(f"{a.daily}: {len(s)} days, {s.index[0].date()} -> {s.index[-1].date()}")
    log(f"Parameters: roof={p['area']}m2, tank={p['tank']}L, norm_use={p['use_norm']}L/d "
        f"({p['use_norm']/p['people']:.1f} Lppd), cons_use={p['use_cons']}L/d ({p['use_cons']/p['people']:.1f} Lppd)")

    r = simulate(s, p)
    y = yearly(r, p)
    enso = a.enso_years

    all_figs = []

    tab = average_water_collected(y, enso, p)
    tab.round(1).to_csv(out / "table_average_water_collected.csv")
    all_figs.append(fig_average_water_collected(tab, p, out))
    all_figs.append(fig_average_rainfall_comparison(y, enso, out))
    all_figs.append(fig_average_vs_el_nino_tanks(r, y, enso, p, out))

    # Average rainfall per month: El Nino vs normal years
    mtab = monthly_rain_by_group(s, y, enso)
    mtab.round(2).to_csv(out / "table_monthly_rainfall_el_nino_vs_normal.csv", index=False)
    all_figs.append(fig_monthly_rainfall(mtab, out))
    all_figs.append(fig_monthly_rainfall_grouped(mtab, out))

    y.to_csv(out / "table_modes_by_rain_year.csv", index=False)
    ep = episodes(r)
    ep.to_csv(out / "table_reserve_episodes.csv", index=False)
    sens = sensitivity(s, a.enso_years, p)
    sens.to_csv(out / "table_modes_sensitivity.csv", index=False)

    policy_comparison(s, a.enso_years, p).to_csv(out / "table_operating_rule_comparison.csv", index=False)
    dsens, deps = demand_sensitivity(s, a.enso_years, p)
    dsens.to_csv(out / "table_modes_demand_sensitivity.csv", index=False)
    deps.to_csv(out / "table_reserve_episodes_by_demand.csv", index=False)

    grid = roof_tank_grid(s, a.enso_years, p)
    grid.to_csv(out / "table_roof_vs_tank.csv", index=False)
    roof_tank_grid(s, a.enso_years, p, floor=1000.0).to_csv(out / "table_roof_vs_tank_floor1000.csv", index=False)
    min_roof(s, a.enso_years, p).to_csv(out / "table_min_roof_area.csv", index=False)
    rvd = roof_vs_demand(s, a.enso_years, p)
    rvd.to_csv(out / "table_roof_vs_demand.csv", index=False)
    all_figs.append(fig_roof_effect(rvd, out))
    all_figs.append(fig_roof_tank(grid, out))

    wet = s[s >= 1.0]
    pd.DataFrame({"percentile_of_wet_days": [75, 90, 95, 99],
                  "daily_rain_mm": [round(np.percentile(wet, q), 1) for q in (75, 90, 95, 99)]}
                 ).to_csv(out / "table_wet_day_percentiles.csv", index=False)

    dry = int(y[~y.rain_year.isin(a.enso_years)].sort_values("rain_mm").rain_year.iloc[len(y) // 3])
    sel = [1998, 1983, 2017, 2023, 2001, dry]
    labels = {1998: "El Niño", 1983: "El Niño", 2017: "Niño Costero", 2023: "Niño Costero",
              2001: "wet, not on El Niño list", dry: "typical dry year"}
    all_figs.append(fig_selected_years(r, sel, p, labels, out))
    all_figs.append(fig_longrun(r, p, out))
    all_figs.append(fig_modes_by_year(y, a.enso_years, out))
    all_figs.append(fig_with_without(y, a.enso_years, out))
    all_figs.append(fig_conditions(s, p, [1998, 2017, 2023], out))
    all_figs.append(fig_longterm_annual_summary(y, a.enso_years, out))
    all_figs.append(fig_additional_deliveries(r, y, a.enso_years, p, out))

    # 20-year projection
    proj_df, meta = project_20_years(y, a.enso_years, horizon=20, cycle=a.enso_cycle,
                                     enso_project_years=a.enso_project_years)
    proj_df.to_csv(out / "table_20yr_projection.csv", index=False)
    all_figs.append(fig_20yr_projection(proj_df, meta, out))

    # Month-by-month tank levels for projected wet vs dry years + Excel-ready CSV
    mt = monthly_tank_levels(r, y, enso)
    pd.concat(mt, names=["group", "i"]).reset_index(level=0).to_csv(out / "table_projection_monthly_tank_levels.csv", index=False)
    all_figs.append(fig_projection_monthly_tank_levels(mt, meta, p, out))
    export_excel_projection(proj_df, out)
    dl = typical_daily_levels(r, y, enso)
    pd.concat(dl, names=["group", "i"]).reset_index(level=0).to_csv(out / "table_projection_daily_typical_year.csv", index=False)
    all_figs.append(fig_projection_daily_tank_levels(dl, meta, p, out))

    e, nrm = group_means(y, a.enso_years)
    bc = boil_cost_per_litre(p)
    log(f"\nBoiling 1 L: {bc['kwh_th']:.4f} kWh thermal, {bc['kg_lo']*1000:.1f}-{bc['kg_hi']*1000:.1f} g LPG, "
        f"PEN {bc['cost_lo']:.3f}-{bc['cost_hi']:.3f}")
    log("\nMean per rain-year                     El Nino |      Other")
    log("-" * 62)
    for k in e.index:
        log(f"  {k:36s} {e[k]:10.1f} | {nrm[k]:10.1f}")

    log(f"\n--- AVERAGE RAINFALL PER MONTH (mm), rain-year order Sep-Aug; "
        f"El Nino n={mtab.attrs['n_el_nino']}, normal n={mtab.attrs['n_normal']} ---")
    log(f"  {'Month':6s}{'El Nino':>10s}{'Normal':>10s}{'Ratio':>8s}")
    for _, row in mtab.iterrows():
        ratio = f"{row.ratio_el_nino_to_normal:7.1f}x" if pd.notna(row.ratio_el_nino_to_normal) else "     n/a"
        log(f"  {row.month:6s}{row.el_nino_mean_mm:10.1f}{row.normal_mean_mm:10.1f}{ratio:>8s}")
    log(f"  {'TOTAL':6s}{mtab.el_nino_mean_mm.sum():10.1f}{mtab.normal_mean_mm.sum():10.1f}")

    log("\n--- 20-YEAR FORWARD PROJECTION (Year 1 = El Niño) ---")
    log(f"Historical ENSO years: {meta['historical_enso_years']} (mean gap: {meta['historical_mean_gap_yr']} yrs, recent: {meta['recent_gap_yr']} yrs)")
    log(f"Projected El Niño cycle: every {meta['predicted_enso_cycle_yr']} years -> Project Years {meta['projected_enso_project_years']}")
    last_row = proj_df.iloc[-1]
    log(f"20-Yr Total Extra Truck Spent WITHOUT System: PEN {last_row['cumulative_spent_without_PEN_low']:,.1f} - {last_row['cumulative_spent_without_PEN_high']:,.1f}")
    log(f"20-Yr Total Extra Truck Spent WITH System:    PEN {last_row['cumulative_spent_with_PEN_low']:,.1f} - {last_row['cumulative_spent_with_PEN_high']:,.1f}")
    log(f"20-Yr Total Money Saved (Water + LPG Offset): PEN {last_row['cumulative_offset_PEN_low']:,.1f} - {last_row['cumulative_offset_PEN_high']:,.1f}")

    summary_text = log_buf.getvalue()
    txt_path = out / "simulation_summary_report.txt"
    txt_path.write_text(summary_text, encoding="utf-8")

    pdf_path = out / "all_simulation_figures.pdf"
    build_summary_pdf(pdf_path, summary_text, all_figs)

    print(f"\nSaved text summary to: {txt_path.resolve()}")
    print(f"Saved combined PDF to: {pdf_path.resolve()}")


if __name__ == "__main__":
    main()