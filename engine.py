# -*- coding: utf-8 -*-
"""
engine.py - the daily rainwater-tank simulator (the "main simulator").

INPUT : a daily rain series (a CSV with date, mm - historical OR Monte Carlo generated) + parameters
OUTPUT: daily results (tank levels, water collected / used / spilled, truck water needed ...) and,
        through aggregate_years(), yearly physical and money-saved tables.

No capex, no opex and no figures live here - only physics and the cash saved by avoiding trucks and LPG.

Command line (simulate any daily rain CSV):
    python engine.py --rain data/lobitos_rain_data.csv --out my_daily_results.csv --tank 3800 --area 60

The model is a direct port of lobitos_rainharvest_model.simulate(); tests.py proves the two give identical
daily results. Differences: (1) the state (tank levels, road-block lag, delivery counter) can be carried from one
chunk of days to the next, (2) trucks saved are measured in litres / 1,100 L (no per-year rounding up).
"""
import argparse
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

CONS, SUPP, IDLE = 0, 1, 2      # day modes: conservation (road blocked) / rain tank supplementing / rain tank not used


# =========================================================================================
# parameters and state
# =========================================================================================
@dataclass(frozen=True)
class Params:
    area: float = 60.0            # usable roof area, m2
    coef: float = 0.8
    first_flush: float = 0.5
    tank: float = 3800.0          # rain tank, L
    ncap: float = 1100.0          # delivered tank, L
    interval: int = 14
    people: int = 4
    use_norm: float = 200.0
    use_cons: float = 80.0
    trig1: float = 10.0
    trig3: float = 20.0
    lag: int = 3
    truck_price_low: float = 50.0
    truck_price_high: float = 70.0
    boil_lpd_low: float = 2.5
    boil_lpd_high: float = 3.0
    t_in: float = 20.0
    eff_low: float = 0.40
    eff_high: float = 0.60
    lhv_mj_kg: float = 45.98
    lpg_price_low: float = 46.0
    lpg_price_high: float = 64.0
    reserve_floor: float = -1.0
    allow_tank_transfer: bool = True

    def with_(self, **kw):
        return replace(self, **kw)


@dataclass
class State:
    """Everything that must be remembered between two chunks of days."""
    R: float = 0.0                # rain tank, L
    N: float = 1100.0             # delivered tank, L
    N0: float = 1100.0            # delivered tank of the 'no rain system' counterfactual, L
    lag_left: int = 0             # days of road-block lag still to run
    tail: tuple = (0.0, 0.0)      # rain of the last two days (for the 3-day rain sum)
    until_delivery: int = 14      # days until a truck delivery is allowed again


def initial_state(p):
    return State(R=0.0, N=p.ncap, N0=p.ncap, lag_left=0, tail=(0.0, 0.0), until_delivery=p.interval)


def make_params(cfg_params, area, tank):
    return Params(**cfg_params).with_(area=float(area), tank=float(tank))


def boil_cost_per_litre(p):
    """LPG needed / cost to boil 1 L from t_in to 100 C. 'low' = efficient stove + cheap LPG, 'high' = the opposite."""
    kj = 4.186 * (100.0 - p.t_in)
    kg_lo = kj / (p.eff_high * p.lhv_mj_kg * 1000.0)
    kg_hi = kj / (p.eff_low * p.lhv_mj_kg * 1000.0)
    return dict(kwh_th=kj / 3600.0, kg_lo=kg_lo, kg_hi=kg_hi,
                cost_lo=kg_lo * p.lpg_price_low / 10.0, cost_hi=kg_hi * p.lpg_price_high / 10.0)


# =========================================================================================
# reading and shaping rain series
# =========================================================================================
def load_rain_csv(path):
    """Daily rain CSV -> pandas Series (index = date, values = mm). Accepts the original file (first two columns)
    or any CSV with columns named date and mm (extra columns are ignored)."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    if "date" in df.columns and "mm" in df.columns:
        df = df[["date", "mm"]]
    else:
        df = df.iloc[:, :2]
        df.columns = ["date", "mm"]
    df["date"] = pd.to_datetime(df["date"])
    s = df.set_index("date")["mm"].astype(float).sort_index()
    if s.isna().any():
        raise SystemExit("NaN values in the rainfall series")
    if len(pd.date_range(s.index[0], s.index[-1], freq="D")) != len(s):
        raise SystemExit("Gaps in the daily rainfall series")
    return s


def rain_year_of(index):
    """Rain-year runs Sep-Aug and is named by the year it ends in."""
    return np.asarray(index.year + (index.month >= 9).astype(int))


def fold_leap_day(values, dates):
    """Return 365 values for a rain-year: 29 Feb rain is added to 28 Feb (total rain is conserved)."""
    values = np.asarray(values, float).copy()
    dates = pd.DatetimeIndex(dates)
    leap = (dates.month == 2) & (dates.day == 29)
    if leap.any():
        k = np.where(leap)[0][0]
        values[k - 1] += values[k]
        values = np.delete(values, k)
    return values


# =========================================================================================
# weather part (road blocking + truck deliveries): independent of tank and roof, so computed once and re-used
# =========================================================================================
@dataclass
class Weather:
    rain: np.ndarray
    blocked: np.ndarray
    deliv: np.ndarray
    lag_left: int
    tail: tuple
    until_delivery: int


def prepare_weather(rain, p, state):
    rain = np.asarray(rain, float)
    n = len(rain)
    ext = np.concatenate([np.asarray(state.tail, float), rain])
    roll3 = ext[2:] + ext[1:-1] + ext[:-2]
    trig = (rain >= p.trig1) | (roll3 >= p.trig3)
    blocked = np.zeros(n, bool)
    left = state.lag_left
    for i in range(n):
        if trig[i]:
            left = p.lag + 1
        if left > 0:
            blocked[i] = True
            left -= 1
    deliv = np.zeros(n, bool)
    until = state.until_delivery
    for i in range(n):
        if until <= 0 and not blocked[i]:
            deliv[i] = True
            until = p.interval
        until -= 1
    tail = tuple(np.concatenate([np.asarray(state.tail, float), rain])[-2:])
    return Weather(rain, blocked, deliv, left, tail, until)


# =========================================================================================
# the daily loop
# =========================================================================================
_COLS = ("R", "N", "N0", "harvest", "overflow", "xfer", "fromR", "unmet", "unmet0", "use", "delivered",
         "emerg_need", "emerg_need0", "boil_lo", "boil_hi")


def run_unit(w, p, state):
    """Simulate one unit (one tank type on one roof) over the days in w. Returns (arrays dict, new State)."""
    rain, blocked, deliv = w.rain, w.blocked, w.deliv
    n = len(rain)
    K = p.area * p.coef
    R, N, N0 = state.R, state.N, state.N0
    out = {k: np.zeros(n) for k in _COLS}
    mode = np.zeros(n, int)
    ncap, tank = p.ncap, p.tank
    cap_lo, cap_hi = p.people * p.boil_lpd_low, p.people * p.boil_lpd_high
    for i in range(n):
        h = max(rain[i] - p.first_flush, 0.0) * K
        R += h
        ov = max(R - tank, 0.0)
        R -= ov
        xfer = 0.0
        if p.allow_tank_transfer and (blocked[i] or rain[i] >= p.trig1):
            free_N = max(0.0, ncap - N)
            if ov > 0.0 and free_N > 0.0:
                xfer = min(ov, free_N)
                N += xfer
                ov -= xfer
        if deliv[i]:
            out["delivered"][i] = ncap - N
            N = ncap
            N0 = ncap
        if blocked[i]:
            use = p.use_cons
            mode[i] = CONS
            fR = min(R, use); R -= fR
            fN = min(N, use - fR); N -= fN
            unmet = use - fR - fN
        else:
            use = p.use_norm
            mode[i] = SUPP if R > 1e-6 else IDLE
            if p.reserve_floor >= 0 and R > p.reserve_floor:
                fR1 = min(R - p.reserve_floor, use); R -= fR1
            else:
                fR1 = 0.0
            fN = min(N, use - fR1); N -= fN
            fR2 = min(R, use - fR1 - fN); R -= fR2
            fR = fR1 + fR2
            unmet = use - fN - fR
        fN0 = min(N0, use); N0 -= fN0
        unmet0 = use - fN0
        if not blocked[i]:                 # roads open: shortfall is bought as extra truck water
            out["emerg_need"][i] = unmet
            out["emerg_need0"][i] = unmet0
            unmet = 0.0
            unmet0 = 0.0
        out["boil_lo"][i] = min(fR, cap_lo)
        out["boil_hi"][i] = min(fR, cap_hi)
        out["R"][i], out["N"][i], out["N0"][i] = R, N, N0
        out["harvest"][i], out["overflow"][i], out["xfer"][i], out["fromR"][i] = h, ov, xfer, fR
        out["unmet"][i], out["unmet0"][i], out["use"][i] = unmet, unmet0, use
    out["mode"] = mode
    out["rain"] = rain
    out["blocked"] = blocked
    new = State(R=R, N=N, N0=N0, lag_left=w.lag_left, tail=w.tail, until_delivery=w.until_delivery)
    return out, new


def simulate(rain, p, state=None):
    """Convenience wrapper. rain = pandas Series (daily). Returns (DataFrame of daily results, end State)."""
    state = initial_state(p) if state is None else state
    w = prepare_weather(rain.values, p, state)
    arr, end = run_unit(w, p, state)
    df = pd.DataFrame(arr, index=rain.index)
    return df, end


# =========================================================================================
# yearly summaries (physical + money saved; NO capex / opex)
# =========================================================================================
def aggregate_years(a, starts, p, R0=0.0):
    """Sum daily arrays into blocks beginning at the indices in `starts` (one block = one rain-year).
    Returns a dict of arrays, one value per block."""
    starts = np.asarray(starts)
    S = lambda x: np.add.reduceat(np.asarray(x, float), starts)
    n_days = np.diff(np.append(starts, len(a["R"])))
    mode = a["mode"]
    R_prev = np.concatenate([[R0], a["R"][:-1]])
    short = (a["unmet"] > 0.5 * a["use"]).astype(float)
    short0 = (a["unmet0"] > 0.5 * a["use"]).astype(float)
    bc = boil_cost_per_litre(p)
    o = {}
    o["days_in_year"] = n_days
    o["rain_mm"] = S(a["rain"])
    o["blocked_days"] = S(a["blocked"])
    o["days_conservation"] = S(mode == CONS)
    o["days_rain_tank_supplementing"] = S(mode == SUPP)
    o["days_rain_tank_not_used"] = S(mode == IDLE)
    # --- water through the system ---
    o["water_collected_L"] = S(a["harvest"])
    o["water_spilled_L"] = S(a["overflow"])
    o["water_moved_to_delivered_tank_L"] = S(a["xfer"])
    o["water_retained_L"] = o["water_collected_L"] - o["water_spilled_L"]
    o["water_used_from_system_L"] = S(a["fromR"])
    o["rain_tank_start_of_year_L"] = R_prev[starts]
    o["rain_tank_max_L"] = np.maximum.reduceat(a["R"], starts)
    # --- trucks ---
    o["truck_water_needed_with_system_L"] = S(a["emerg_need"])
    o["truck_water_needed_without_system_L"] = S(a["emerg_need0"])
    o["truck_water_avoided_L"] = o["truck_water_needed_without_system_L"] - o["truck_water_needed_with_system_L"]
    o["truck_deliveries_saved"] = o["truck_water_avoided_L"] / p.ncap
    # --- water security (non-cash) ---
    o["unmet_demand_with_system_L"] = S(a["unmet"])
    o["unmet_demand_without_system_L"] = S(a["unmet0"])
    o["days_short_with_system"] = S(short)
    o["days_short_without_system"] = S(short0)
    o["days_short_avoided"] = o["days_short_without_system"] - o["days_short_with_system"]
    # --- heating (drinking water boiled with LPG) ---
    o["heating_litres_boiled_low"] = S(a["boil_lo"])
    o["heating_litres_boiled_high"] = S(a["boil_hi"])
    o["heating_LPG_kg_low"] = o["heating_litres_boiled_low"] * bc["kg_lo"]
    o["heating_LPG_kg_high"] = o["heating_litres_boiled_high"] * bc["kg_hi"]
    # --- money saved (cash only) ---
    o["savings_trucks_PEN_low"] = o["truck_deliveries_saved"] * p.truck_price_low
    o["savings_trucks_PEN_high"] = o["truck_deliveries_saved"] * p.truck_price_high
    o["savings_heating_PEN_low"] = o["heating_litres_boiled_low"] * bc["cost_lo"]
    o["savings_heating_PEN_high"] = o["heating_litres_boiled_high"] * bc["cost_hi"]
    o["savings_total_PEN_low"] = o["savings_trucks_PEN_low"] + o["savings_heating_PEN_low"]
    o["savings_total_PEN_high"] = o["savings_trucks_PEN_high"] + o["savings_heating_PEN_high"]
    o["savings_total_PEN_mid"] = (o["savings_total_PEN_low"] + o["savings_total_PEN_high"]) / 2.0
    # --- benchmark for cost-per-litre comparisons done in Excel ---
    o["truck_water_price_PEN_per_L_low"] = np.full(len(starts), p.truck_price_low / p.ncap)
    o["truck_water_price_PEN_per_L_high"] = np.full(len(starts), p.truck_price_high / p.ncap)
    return o


def year_starts(labels):
    """Indices where a new label (rain-year) starts."""
    labels = np.asarray(labels)
    return np.concatenate([[0], np.where(labels[1:] != labels[:-1])[0] + 1])


# =========================================================================================
# command line: simulate any daily rain CSV
# =========================================================================================
def main():
    ap = argparse.ArgumentParser(description="Simulate one unit on a daily rain CSV")
    ap.add_argument("--rain", required=True, help="daily rain CSV (date, mm)")
    ap.add_argument("--out", default="engine_daily_results.csv")
    ap.add_argument("--yearly-out", default=None, help="optional yearly summary CSV")
    for k, v in Params().__dict__.items():
        if isinstance(v, bool):
            continue
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    a = ap.parse_args()
    p = Params(**{k: getattr(a, k) for k in Params().__dict__ if not isinstance(getattr(Params(), k), bool)})
    s = load_rain_csv(a.rain)
    df, _ = simulate(s, p)
    df.to_csv(a.out, index_label="date")
    print(f"Wrote {a.out} ({len(df)} days)")
    if a.yearly_out:
        ry = rain_year_of(df.index)
        agg = aggregate_years({k: (df[k].values if k in df else None) for k in df.columns}, year_starts(ry), p)
        out = pd.DataFrame(agg)
        out.insert(0, "rain_year", ry[year_starts(ry)])
        out.to_csv(a.yearly_out, index=False)
        print(f"Wrote {a.yearly_out}")


if __name__ == "__main__":
    main()
