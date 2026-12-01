# -*- coding: utf-8 -*-
"""
roofs.py - turns a roof sample (e.g. Google Open Buildings footprints) into a few roof-size classes.

Roof settings live in config.py:  roof_file, roof_area_col, roof_usable_fraction, roof_min_m2, roof_max_m2,
roof_n_classes, roof_default_m2.   No roof file -> one class of roof_default_m2 (60 m2) is used.

Each class has: a label, a representative usable area (the median of the roofs in it) and a weight (share of houses).
The simulation runs once per class (x tank type); the fleet result is the weighted mix of the classes.
"""
import numpy as np
import pandas as pd

AREA_COLUMN_GUESSES = ["area_in_meters", "area_m2", "roof_area_m2", "roof_area", "area", "m2", "footprint_m2"]


def load_roof_classes(cfg):
    """Returns (classes DataFrame, raw usable roof areas array or None)."""
    if not cfg.roof_file:
        cls = pd.DataFrame([dict(roof_class="R1", roof_label=f"{cfg.roof_default_m2:g} m² (assumed, no roof file)",
                                 roof_area_m2=float(cfg.roof_default_m2), weight=1.0, n_roofs=0)])
        return cls, None
    df = pd.read_csv(cfg.roof_file)
    col = cfg.roof_area_col
    if col is None:
        low = {c.lower(): c for c in df.columns}
        col = next((low[g] for g in AREA_COLUMN_GUESSES if g in low), None)
        if col is None:
            nums = df.select_dtypes("number").columns
            if len(nums) == 0:
                raise SystemExit("roofs file has no numeric column - set roof_area_col in config.py")
            col = nums[0]
    a = pd.to_numeric(df[col], errors="coerce").dropna().values.astype(float) * cfg.roof_usable_fraction
    a = a[(a >= cfg.roof_min_m2) & (a <= cfg.roof_max_m2)]
    if len(a) < cfg.roof_n_classes:
        raise SystemExit(f"only {len(a)} roofs left after filtering - check roof_min_m2 / roof_max_m2")
    a_sorted = np.sort(a)
    groups = np.array_split(a_sorted, cfg.roof_n_classes)
    rows = []
    for i, g in enumerate(groups, 1):
        rows.append(dict(roof_class=f"R{i}", roof_label=f"{g.min():.0f}-{g.max():.0f} m² (class {i} of {cfg.roof_n_classes})",
                         roof_area_m2=float(np.median(g)), weight=len(g) / len(a), n_roofs=len(g)))
    return pd.DataFrame(rows), a_sorted
