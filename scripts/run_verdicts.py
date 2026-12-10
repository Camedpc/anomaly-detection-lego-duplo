"""Run duplo_anomaly/verdict.py on many scans of the dataset.

    python scripts/run_verdicts.py --data DATASET_DIR --models MODELS_DIR --out OUT_DIR
           [--split evaluation|extra|all] [--label good|defective] [--fold K] [--not-fold K] [--refs REFS.npz] [--limit N]

Writes OUT_DIR/<scan_id>/ (verdict.json, verdict.png, fused_ratio.npy, poses.npz, ...). Nothing is written into the dataset.
--fold K keeps the good scans of fold K and every defective scan (what a model trained without fold K should be tested on).
"""
import argparse, csv, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "duplo_anomaly"))
import verdict as V  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--models", default=str(ROOT / "models")); ap.add_argument("--out", required=True)
ap.add_argument("--split", default="evaluation"); ap.add_argument("--label"); ap.add_argument("--fold", type=int); ap.add_argument("--not-fold", type=int)
ap.add_argument("--refs"); ap.add_argument("--step", type=int, default=2); ap.add_argument("--limit", type=int); ap.add_argument("--scan", action="append", help="only these scan ids")
a = ap.parse_args()
rows = list(csv.DictReader(open(Path(a.data) / "metadata.csv")))
sel = [r for r in rows if (a.split == "all" or r["split"] == a.split) and (not a.label or r["label"] == a.label) and (not a.scan or r["scan_id"] in a.scan)]
if a.fold is not None: sel = [r for r in sel if r["label"] == "defective" or r["fold"] == str(a.fold)]
if a.not_fold is not None: sel = [r for r in sel if r["label"] == "good" and r["fold"] != str(a.not_fold)]
sel = sel[: a.limit] if a.limit else sel
for i, r in enumerate(sel):
    t0 = time.time(); res = V.run(Path(a.data) / r["folder"], a.models, step=a.step, out=Path(a.out) / r["scan_id"], log=lambda *x: None, refs=a.refs)
    print(f"[{i + 1}/{len(sel)}] {r['scan_id']} {r['colour']} {r['pose']} {r['label']}: {res.get('verdict')} score {res.get('score')} ({time.time() - t0:.0f} s)", flush=True)
