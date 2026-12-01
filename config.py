# -*- coding: utf-8 -*-
"""
config.py - EVERY parameter of the project lives here.

Change values here (or give a JSON file with overrides:  python run_all.py --config my_settings.json).
The JSON file only needs the keys you want to change, e.g.
    {"params": {"first_flush": 1.0}, "n_houses": 420, "roof_file": "data/roofs_lobitos.csv"}
"""
import copy
import json
from dataclasses import dataclass, field, asdict


def _default_scenarios():
    return [
        dict(key="historical_frequency",
             title="Base case: historical El Niño frequency (a wet El Niño year occurs with probability 4/44, about 9%, each year)",
             short="Base case: historical frequency",
             kind="probability", p_wet=None,
             force_year1_elnino = True),          # None -> use (number of El Niño years) / (number of complete years)
        dict(key="gap_2_7",
             title="Optimistic case: El Niño returns every 2 to 7 years (gap drawn at random each time)",
             short="Optimistic case: El Niño every 2-7 yrs",
             kind="gap_range", gap_min=2, gap_max=7,
             force_year1_elnino = True),
        dict(key="fixed_7",
             title="Spreadsheet-style case: El Niño every 7 years, starting in project year 1",
             short="Spreadsheet-style: El Niño every 7 yrs",
             kind="fixed_gap", gap=7, first_year=1,
             force_year1_elnino = True),
        dict(key="no_el_nino",
             title="Dry worst case: no El Niño at all during the 20 years",
             short="Dry worst case: no El Niño",
             kind="none"),
    ]


@dataclass
class Config:
    # ---------------- data ----------------
    rain_csv: str = "data/lobitos_rain_data.csv"       # daily rain, first two columns = date, mm
    out_root: str = "outputs"
    seed: int = 2026
    el_nino_rain_years: list = field(default_factory=lambda: [1983, 1998, 2017, 2023])   # rain-year = Sep-Aug, named by the year it ends

    # ---------------- physical model (engine.Params; area and tank are set per unit below) ----------------
    params: dict = field(default_factory=lambda: dict(
        coef=0.8,                 # roof runoff coefficient
        first_flush=0.5,          # mm removed from every rainy day
        ncap=1100.0,              # delivered (truck-filled) tank, L
        interval=14,              # days between regular truck deliveries
        people=4,
        use_norm=200.0,           # L/day household demand, normal days
        use_cons=80.0,            # L/day on blocked-road days
        trig1=10.0, trig3=20.0, lag=3,        # road blocked if rain >= trig1 mm/day or >= trig3 mm over 3 days, plus lag days
        truck_price_low=50.0, truck_price_high=70.0,     # S/ per extra 1,100 L truck order
        boil_lpd_low=2.5, boil_lpd_high=3.0,             # litres of drinking water boiled per person per day
        t_in=20.0, eff_low=0.40, eff_high=0.60, lhv_mj_kg=45.98,
        lpg_price_low=46.0, lpg_price_high=64.0,         # S/ per 10 kg LPG cylinder
        reserve_floor=-1.0,       # -1 = delivered tank first, rain tank second
        allow_tank_transfer=True))

    # ---------------- tank types (a unit = one tank type on one roof) ----------------
    tank_types: list = field(default_factory=lambda: [
        dict(key="new_3800L", label="New 3,800 L tank", tank_L=3800.0, share=0.30),
        dict(key="retrofit_1100L", label="Retrofit of existing 1,100 L tank", tank_L=1100.0, share=0.70)])

    # ---------------- roofs ----------------
    roof_default_m2: float = 60.0         # used when no roof file is given
    roof_file: str = None                 # e.g. "data/roofs_lobitos.csv" (CSV with a roof-area column, e.g. Google Open Buildings 'area_in_meters')
    roof_area_col: str = None             # None = auto-detect (area_in_meters, area_m2, area, ...)
    roof_usable_fraction: float = 1.0     # share of the footprint that actually drains to the tank
    roof_min_m2: float = 10.0             # footprints outside min..max (usable m2) are dropped as sheds / non-houses
    roof_max_m2: float = 400.0
    roof_n_classes: int = 5               # roofs are grouped into this many equal-count size classes

    # ---------------- fleet ----------------
    n_houses: int = 230
    fx_pen_per_usd: float = 3.42          # S/ per US$1, used for the USD columns and report tables (update to your report date)
    sample_plan_el_nino_years: list = field(default_factory=lambda: [5, 15])   # El Niño project years in the simple 20-year plan for Excel

    # ---------------- weather Monte Carlo ----------------
    horizon_years: int = 20
    n_realisations: int = 300
    workers: int = 1                      # >1 uses several CPU cores in step 3
    export_daily_examples: int = 5        # realisations written as daily rain CSVs (all of them if --write-daily-all)
    scenarios: list = field(default_factory=_default_scenarios)


def load_config(path=None):
    cfg = Config()
    if path:
        with open(path, encoding="utf-8") as f:
            over = json.load(f)
        for k, v in over.items():
            if k == "params":
                cfg.params.update(v)
            elif hasattr(cfg, k):
                setattr(cfg, k, v)
            else:
                raise KeyError(f"Unknown config key: {k}")
    return cfg


def config_dict(cfg):
    return copy.deepcopy(asdict(cfg))
