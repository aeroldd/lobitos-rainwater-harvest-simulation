# -*- coding: utf-8 -*-
"""
economics_export.py - turns simulation results into the two CSV layouts:

  * economics_*.csv  : WIDE, one row per (realisation, year, tank type, roof class). Cash saved only - NO capex, NO opex.
                       Add the savings columns in Excel to get the total money saved by one unit.
  * physical_*.csv   : the same rows with all the physical detail (days, tank levels, shortages, water balance).

Money saved per unit = savings_trucks + savings_heating   (savings_total_* columns already add them).
System cost per litre is NOT exported (it needs your capex and opex): in Excel use
    cost per litre = (capex + PV of opex and replacements) / PV of water_used_from_system_L
and compare with truck_water_price_PEN_per_L_low / _high.
"""
import numpy as np
import pandas as pd

ID_COLS = ["scenario", "realisation", "project_year", "rain_year_used", "el_nino_year",
           "tank_type", "tank_label", "roof_class", "roof_label", "roof_area_m2"]

ECON_COLS = ["rain_mm",
             "water_collected_L", "water_used_from_system_L", "water_spilled_L",
             "truck_deliveries_saved", "truck_water_avoided_L", "savings_trucks_PEN_low", "savings_trucks_PEN_high",
             "heating_litres_boiled_low", "heating_litres_boiled_high", "savings_heating_PEN_low", "savings_heating_PEN_high",
             "savings_total_PEN_low", "savings_total_PEN_high", "savings_total_PEN_mid",
             "savings_total_USD_low", "savings_total_USD_high", "savings_total_USD_mid",
             "truck_water_price_PEN_per_L_low", "truck_water_price_PEN_per_L_high"]

DATA_DICTIONARY = [
    ("scenario", "", "Scenario title (which El Niño rule produced the weather); 'Historical record' for the real years"),
    ("realisation", "", "Monte Carlo run number (0 = the real historical record)"),
    ("project_year", "", "Project year 1..20 (blank for the historical record)"),
    ("rain_year_used", "", "Real rain-year (Sep-Aug, named by the year it ends) whose daily rain was used for this year"),
    ("el_nino_year", "TRUE/FALSE", "TRUE if that real rain-year is on the El Niño list in config.py"),
    ("tank_type / tank_label", "", "New 3,800 L tank or retrofit of the existing 1,100 L tank"),
    ("roof_class / roof_label / roof_area_m2", "m²", "Roof size class and the usable roof area simulated"),
    ("rain_mm", "mm", "Rain in the rain-year"),
    ("water_collected_L", "L", "Roof runoff after the first flush, before spilling (what the roof delivers to the tank)"),
    ("water_used_from_system_L", "L", "Water actually drawn from the rain tank for the household"),
    ("water_spilled_L", "L", "Runoff lost because the tanks were full"),
    ("truck_deliveries_saved", "1,100 L orders", "Extra truck orders avoided = (truck water needed without system - with system) / 1,100 L. Fractional on purpose (no rounding)"),
    ("truck_water_avoided_L", "L", "Litres of extra truck water avoided"),
    ("savings_trucks_PEN_low / _high", "S/", "truck_deliveries_saved x truck price (S/50 low, S/70 high per 1,100 L order)"),
    ("heating_litres_boiled_low / _high", "L", "Drinking water boiled that came from the rain tank (2.5 / 3.0 L per person per day cap)"),
    ("savings_heating_PEN_low / _high", "S/", "LPG cost avoided by boiling that water (low = efficient stove and cheap LPG; high = the opposite)"),
    ("savings_total_PEN_low / _high / _mid", "S/", "savings_trucks + savings_heating (mid = average of low and high). Cash only: NO capex, NO opex"),
    ("savings_total_USD_low / _high / _mid", "US$", "The same totals converted at config.fx_pen_per_usd (default S/3.42 per US$1)"),
    ("truck_water_price_PEN_per_L_low / _high", "S/ per L", "Benchmark: price per litre of extra truck water, to compare with your system cost per litre"),
]


def add_usd(agg, fx):
    """Add US$ copies of the total savings (works on arrays of any shape)."""
    for s in ("low", "high", "mid"):
        agg[f"savings_total_USD_{s}"] = agg[f"savings_total_PEN_{s}"] / fx
    return agg


def build_rows(agg, ids):
    """agg: dict of arrays from engine.aggregate_years. ids: dict of ID_COLS -> scalars or arrays of the same length."""
    n = len(next(iter(agg.values())))
    d = {}
    for c in ID_COLS:
        v = ids.get(c, "")
        d[c] = np.full(n, v, dtype=object) if np.isscalar(v) or v is None else np.asarray(v)
    for k, v in agg.items():
        d[k] = v
    return pd.DataFrame(d)


def split_tables(df):
    econ = df[ID_COLS + ECON_COLS].copy()
    phys_cols = [c for c in df.columns if c not in ID_COLS and c not in ECON_COLS]
    phys = df[ID_COLS + ["rain_mm"] + [c for c in phys_cols if c != "rain_mm"]].copy()
    return econ, phys


def round_for_csv(df):
    out = df.copy()
    for c in out.columns:
        if out[c].dtype.kind == "f":
            out[c] = out[c].round(3 if "price" in c else 2)
    return out


def write_data_dictionary(path):
    pd.DataFrame(DATA_DICTIONARY, columns=["column", "unit", "meaning"]).to_csv(path, index=False)
