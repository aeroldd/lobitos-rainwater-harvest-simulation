# -*- coding: utf-8 -*-
"""
run_all.py - run the whole pipeline in order:

   0. (optional) tests                       python tests.py
   1. step1_historical     simulate every real year          -> csv/, figures/ (Figure 1.x)
   2. step2_weather_mc     Monte Carlo weather               -> csv/, figures/ (Figure 2.x)
   3. step3_run_scenarios  engine on every future            -> csv/, figures/ (Figure 3.x)
   4. report_pdf           one PDF with everything           -> report.pdf

Examples
   python run_all.py                                   # everything, default settings (config.py)
   python run_all.py --quick                           # 30 realisations: a fast trial run
   python run_all.py --config my_settings.json         # override any setting (roof file, first flush, n_houses ...)
   python run_all.py --workers 4 --run-id final        # use 4 CPU cores, name the output folder
Each run gets its own folder  outputs/<run-id>/  with csv/, figures/, report.pdf and run_manifest.json.
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy
import pandas

import report_pdf
import step1_historical as S1
import step2_weather_mc as S2
import step3_run_scenarios as S3
from config import config_dict, load_config


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description="Lobitos rainwater harvesting: run the full pipeline")
    ap.add_argument("--rain", default=None, help="daily rain CSV (overrides config.rain_csv)")
    ap.add_argument("--config", default=None, help="JSON file with settings to override")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--n-realisations", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--quick", action="store_true", help="30 realisations (fast trial run)")
    ap.add_argument("--write-daily-all", action="store_true", help="write daily rain CSVs for EVERY realisation (large files)")
    ap.add_argument("--run-tests", action="store_true")
    a = ap.parse_args()

    cfg = load_config(a.config)
    if a.rain: cfg.rain_csv = a.rain
    if a.out_root: cfg.out_root = a.out_root
    if a.n_realisations: cfg.n_realisations = a.n_realisations
    if a.quick: cfg.n_realisations = 30
    if a.workers: cfg.workers = a.workers
    if a.seed is not None: cfg.seed = a.seed
    if not Path(cfg.rain_csv).exists():
        sys.exit(f"Rain CSV not found: {cfg.rain_csv}  (put it in data/ or use --rain)")

    run_id = a.run_id or datetime.now().strftime("run_%Y%m%d_%H%M")
    run_dir = Path(cfg.out_root) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    log_lines = []
    def log(msg):
        print(msg, flush=True); log_lines.append(msg)

    manifest = dict(started=datetime.now().isoformat(timespec="seconds"), command=" ".join(sys.argv), rain_csv=cfg.rain_csv, rain_md5=md5(cfg.rain_csv),
                    python=platform.python_version(), numpy=numpy.__version__, pandas=pandas.__version__, matplotlib=matplotlib.__version__, config=config_dict(cfg))
    if cfg.roof_file and Path(cfg.roof_file).exists():
        manifest["roof_md5"] = md5(cfg.roof_file)
    t0 = time.time()
    if a.run_tests:
        import subprocess
        if subprocess.call([sys.executable, "tests.py"]) != 0:
            sys.exit("Tests failed - fix before running")
    log(f"Run folder: {run_dir}")
    S1.run(cfg, run_dir, log)
    log(f"   ({time.time() - t0:.0f}s)")
    S2.run(cfg, run_dir, write_daily_all=a.write_daily_all, log=log)
    log(f"   ({time.time() - t0:.0f}s)")
    S3.run(cfg, run_dir, workers=cfg.workers, log=log)
    log(f"   ({time.time() - t0:.0f}s)")
    manifest["finished"] = datetime.now().isoformat(timespec="seconds")
    manifest["seconds"] = round(time.time() - t0)
    pdf = report_pdf.build(cfg, run_dir, manifest)
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"\nDONE in {time.time() - t0:.0f}s.  Report: {pdf}")
    log(f"Excel files: {run_dir / 'csv'}  ->  economics_<scenario>.csv, excel_20yr_plan_per_unit.csv, fleet_yearly_<scenario>.csv")


if __name__ == "__main__":
    main()
