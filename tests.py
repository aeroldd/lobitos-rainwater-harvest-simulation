# -*- coding: utf-8 -*-
"""
tests.py - quick sanity checks. Run:  python tests.py
1. Mass balance: water in = water out + change in storage.
2. Physical limits: tanks never negative / above capacity.
3. No rain -> nothing collected, nothing saved.
4. Chaining: simulating year by year (carrying the state) gives the same answer as one continuous run.
5. (If your original lobitos_rainharvest_model.py is in this folder or its parent) the new engine reproduces the
   original model's daily results exactly.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import engine as E
from config import load_config

cfg = load_config()
RAIN = cfg.rain_csv if Path(cfg.rain_csv).exists() else None
ok_all = True


def check(name, cond, detail=""):
    global ok_all
    ok_all &= bool(cond)
    print(("PASS  " if cond else "FAIL  ") + name + (f"   {detail}" if detail else ""))


p = E.make_params(cfg.params, 60.0, 3800.0)
s = E.load_rain_csv(RAIN)

# --- 1/2: mass balance and limits on the full record ---
df, end = E.simulate(s, p)
lhs = end.R - 0.0
rhs = (df.harvest - df.overflow - df.xfer - df.fromR).sum()
check("rain-tank mass balance (collected - spilled - moved - used = change in tank)", abs(lhs - rhs) < 1e-6, f"diff {lhs - rhs:.2e} L")
check("rain tank within 0..capacity", df.R.min() >= -1e-9 and df.R.max() <= p.tank + 1e-9, f"max {df.R.max():.0f} L")
check("delivered tank within 0..capacity", df.N.min() >= -1e-9 and df.N.max() <= p.ncap + 1e-9)
check("truck water avoided is never negative on any day", (df.emerg_need0 - df.emerg_need).min() > -1e-9, f"min {(df.emerg_need0 - df.emerg_need).min():.2e} L")

# --- 3: zero rain ---
z = pd.Series(np.zeros(400), index=pd.date_range("2000-09-01", periods=400))
dz, _ = E.simulate(z, p)
check("no rain: nothing collected or used from the rain tank", dz.harvest.sum() == 0 and dz.fromR.sum() == 0)
check("no rain: truck water needed is the same with and without the system", abs(dz.emerg_need.sum() - dz.emerg_need0.sum()) < 1e-9)

# --- 4: chaining ---
ry = E.rain_year_of(s.index)
state = E.initial_state(p)
parts = []
for y in np.unique(ry):
    chunk = s[ry == y]
    d, state = E.simulate(chunk, p, state)
    parts.append(d)
chained = pd.concat(parts)
cols = ["R", "N", "N0", "harvest", "overflow", "fromR", "emerg_need", "emerg_need0"]
check("year-by-year (state carried) equals one continuous run", np.allclose(chained[cols].values, df[cols].values, atol=1e-9))

# --- 5: against the original model ---
for folder in (Path("."), Path(".."), Path("legacy")):
    if (folder / "lobitos_rainharvest_model.py").exists():
        sys.path.insert(0, str(folder.resolve()))
        break
try:
    import lobitos_rainharvest_model as old
    for ff in (0.0, 0.5, 1.0):
        for tank in (1100.0, 3800.0):
            po = old.make_params(first_flush=ff, tank=tank)
            ro = old.simulate(s, po)
            pn = E.make_params(cfg.params, 60.0, tank).with_(first_flush=ff)
            dn, _ = E.simulate(s, pn)
            same = all(np.allclose(ro[a].values, dn[b].values, atol=1e-9) for a, b in
                       [("R", "R"), ("N", "N"), ("N0", "N0"), ("harvest", "harvest"), ("overflow", "overflow"), ("fromR", "fromR"),
                        ("emerg_need", "emerg_need"), ("emerg_need0", "emerg_need0"), ("boil_lo", "boil_lo"), ("boil_hi", "boil_hi")])
            same &= bool((ro["blocked"].values == dn["blocked"].values).all()) and bool((ro["mode"].values == dn["mode"].values).all())
            check(f"matches original model (first flush {ff:g} mm, tank {tank:g} L)", same)
except ImportError:
    print("SKIP  comparison with the original model (lobitos_rainharvest_model.py not found)")

print("\nALL TESTS PASSED" if ok_all else "\nSOME TESTS FAILED")
sys.exit(0 if ok_all else 1)
