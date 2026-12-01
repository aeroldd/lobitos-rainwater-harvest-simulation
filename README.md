# Lobitos rainwater harvesting - simulation pipeline

## 1. What is in the folder
```
config.py                 ALL settings (physical parameters, tank types, roofs, scenarios, houses, fx rate)
engine.py                 the daily tank simulator ("main simulator"): rain CSV in -> daily results out
step1_historical.py       simulate every real year -> historical CSVs + Figure 1.x
step2_weather_mc.py       Monte Carlo weather (many possible 20-year futures) -> CSVs + Figure 2.x
step3_run_scenarios.py    run the engine on every future -> Excel-ready CSVs + Figure 3.x
economics_export.py       column layout of the Excel CSVs (cash saved only, no capex/opex)
roofs.py                  turns a roof CSV into size classes
report_pdf.py             builds report.pdf from a finished run
run_all.py                runs steps 1 -> 2 -> 3 -> report in order
tests.py                  sanity checks (mass balance, chaining, same answers as the original model)
legacy/                   your original lobitos_rainharvest_model.py (used only by tests.py)
data/                     your input CSVs
outputs/<run-id>/         csv/  figures/  report.pdf  run_manifest.json  run_log.txt
```
Data flow: `rain csv -> step1 (historical_daily_simulation.csv) -> step2 (weather_plan_*.csv) -> step3 (economics_*.csv) -> report.pdf`.
`engine.py` can also be used alone on any daily rain CSV: `python engine.py --rain some_rain.csv --out result.csv --tank 3800 --area 60`.

## 2. Procedure
1. Install once: `pip install numpy pandas matplotlib`
2. Put `lobitos_rain_data.csv` (and later `roofs_lobitos.csv`) in `data/`.
3. `python tests.py`  - every line should say PASS.
4. `python run_all.py --quick --run-id trial`  - 30 realisations, about 20 seconds. Open `outputs/trial/report.pdf`.
5. `python run_all.py --run-id final`  - 300 realisations (about 1 minute with 1 roof size, about 5 minutes with 5 roof classes; add `--workers 4` to use more cores).
6. To change anything (roof file, first flush, number of houses, fx rate, scenarios) edit `config.py` or copy `example_settings.json`, edit it and run `python run_all.py --config my_settings.json --run-id test2`. Each run has its own folder, so nothing is overwritten.
7. Roofs: put the CSV in `data/`, set `roof_file` (and, if needed, `roof_area_col`, `roof_usable_fraction`, `roof_min_m2`, `roof_max_m2`, `roof_n_classes`). Roofs are grouped into equal-count size classes; each class is simulated with every tank type and weighted by its share of houses.

## 3. Files for Excel (in outputs/<run-id>/csv/)
| File | Use |
|---|---|
| `economics_<scenario>.csv` | One row per realisation x project year x tank type x roof class. Cash saved only: `savings_trucks`, `savings_heating`, `savings_total` (PEN low/high/mid, plus USD). Also water collected, used, spilled, truck deliveries saved. **No capex, no opex.** |
| `excel_20yr_plan_per_unit.csv` | The simple spreadsheet table: per unit and project year, an *expected-value* column (El Niño with historical probability) and a *sampled plan* column (El Niño only in the years set by `sample_plan_el_nino_years`, default 5 and 15). Start here. |
| `fleet_yearly_<scenario>.csv` | All `n_houses` houses together, per realisation and year (all installed from year 1). |
| `economics_historical.csv` | The same layout for the real years 1982-2025. |
| `scenario_comparison_per_unit.csv`, `scenario_comparison_fleet.csv` | Means and percentiles for the report tables. |
| `physical_<scenario>.csv` | Same rows with days of shortage, tank levels, water balance. |
| `historical_daily_simulation.csv` | Day-by-day tank results for one baseline unit. |
| `weather_plan_<scenario>.csv` | Which real rain-year each project year used (compact). `weather_daily_examples_<scenario>.csv` has the first few futures as daily rain in the original CSV layout (`--write-daily-all` writes all). |
| `data_dictionary.csv` | Every column explained. |

Money saved by one unit = `savings_trucks + savings_heating` (the `savings_total` columns already add them). Not exported because it needs your capex and opex: **system cost per litre** =
`(Capex + NPV(rate, opex and replacements years 1..20)) / NPV(rate, water_used_from_system_L years 1..20)`; compare with `truck_water_price_PEN_per_L_low/high`.

Suggested Excel layout for your three streams (years 0..20 across): savings per unit from `excel_20yr_plan_per_unit.csv` x number of units installed;
1) **Project**: cash out = capex of the units built each year; cash in = grants (% of capex) + product sales (price x units); NPV, funding gap.
2) **Community**: cash out = product sales + household opex/replacements; cash in = savings. Product sales cancel between 1 and 2, so the combined result excludes them (grants are an outside transfer: show combined NPV with and without grants).
3) **Household**: price + opex out, savings in; simple and discounted payback = first year the cumulative total stays above zero.

## 4. Analysing the simulation for the lab report (brief)
1. **Describe the data and the historical behaviour** (Figures 1.1-1.8): annual and monthly rain, El Niño vs normal, tank levels in a wet and a dry year, where the collected water goes, truck water with and without the system, shortage days. Message: in normal years the system saves little; El Niño years deliver most of the benefit and a lot of water spills.
2. **State the method** (report page "Methodology"): engine, real-year resampling, 4 El Niño years, scenarios. Cite the PISCO dataset and say the El Niño list is hand-picked.
3. **Justify the El Niño assumption** (Figures 2.1-2.6): base case = historical frequency (4 in 44 years); the 2-7 year rule is the optimistic case because it produces about 2.4 times more El Niño years than the record.
4. **Report savings** (Figures 3.2-3.7, Tables 2-3): per unit and for all 230 houses, with ranges (10th-90th percentile), for each scenario; the physical limit (spill, tank size); roof-size effect.
5. **Do the economics in Excel** from `excel_20yr_plan_per_unit.csv` and the `economics_*.csv` files: three streams, NPV at 8%, payback, break-even price for each grant share, cost per litre vs truck water.
6. **Sensitivity**: re-run with a different JSON for first flush, demand, truck price, tank size, roof classes, number of houses; compare run folders. Check the El Niño frequency separately (it matters most).
7. **State limitations**: 4 El Niño events, gridded rain data, no climate trend, constant prices, savings = trucks + LPG only (water security shown separately), tanks start empty, weather identical for all houses in a run, roofs in classes.
8. **Reproducibility**: quote the run id, seed and `run_manifest.json` (parameters, input file checksum, versions).

## 5. Key modelling choices (so you can defend them)
* Trucks saved = litres of extra truck water avoided / 1,100 L. This is fractional on purpose; the old per-year round-up created artefacts.
* Weather for a project year is a whole real rain-year; 29 Feb is folded into 28 Feb. Tank water carries over between years inside a future.
* The El Niño rule only controls how often wet years are drawn. Rain amounts always come from the four real El Niño years.
* Fleet results assume all houses are installed from year 1; do the build-out schedule in Excel.
