"""Build the good-brick reference and the threshold (verdict_refs.npz) from the fused maps of good scans.

    python scripts/build_reference.py --runs OUT_DIR --data DATASET_DIR --out refs.npz [--k 4] [--not-fold K]

OUT_DIR/<scan_id>/ must hold verdict.json (colour, lie) and fused_ratio.npy, as written by scripts/run_verdicts.py
(a run without a reference still writes them; its verdict is "unknown").

Recipe (the one of the shipped verdict_refs.npz), per colour x lie, over the good scans only:
  mu   = mean of the good scans' fused maps (fused map = 25th percentile over views / the brick's own median),
         texels seen in 3 or more scans;
  sd   = one number: spread of the leave-one-out residuals (each good map minus the mean of the others);
  each good scan is scored against the mean of the OTHER good scans (leave-one-out), score = max of the 3x3-averaged z map;
  thr  = mean + k sd of those good scores, over every colour and lie (k = 4).
Writes keys mu_<colour>|<lie>, sd_<colour>|<lie>, thr.
Note: the published 5-fold numbers used a variant of this reference that is also symmetrised over the brick's symmetries
(see docs/EVALUATION.md); expect small differences.
"""
import argparse, csv, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "duplo_anomaly"))
import verdict as V  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--runs", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--k", type=float, default=4.0); ap.add_argument("--not-fold", type=int, help="leave out the good scans of this fold"); a = ap.parse_args()
meta = {r["scan_id"]: r for r in csv.DictReader(open(Path(a.data) / "metadata.csv"))}
groups = {}
for d in sorted(Path(a.runs).iterdir()):
    m = meta.get(d.name)
    if m is None or m["label"] != "good" or not (d / "fused_ratio.npy").exists(): continue
    if a.not_fold is not None and m["fold"] == str(a.not_fold): continue
    v = json.load(open(d / "verdict.json")); groups.setdefault(f"{v['colour']}|{v['lie']}", []).append((d.name, np.load(d / "fused_ratio.npy").astype(np.float32)))
refs, scores = {}, []
for key, items in sorted(groups.items()):
    if len(items) < 3: print(f"{key}: only {len(items)} good scans, skipped"); continue
    G = np.array([x for _, x in items]); n = np.isfinite(G).sum(0); tot = np.nansum(G, 0); mu = np.where(n >= 3, tot / np.maximum(n, 1), np.nan)
    loo = []
    for i in range(len(G)):
        ni = n - np.isfinite(G[i]); loo.append(np.where(ni >= 3, (tot - np.nan_to_num(G[i])) / np.maximum(ni, 1), np.nan))
    sd = float(np.nanstd(np.array([G[i] - loo[i] for i in range(len(G))])))
    s = [V.zscore_map(G[i], loo[i], sd)[1] for i in range(len(G))]; scores += s
    refs["mu_" + key] = mu.astype(np.float32); refs["sd_" + key] = np.float32(sd)
    print(f"{key}: {len(items)} good scans, sd {sd:.4f}, good scores {min(s):.2f}-{max(s):.2f}")
thr = float(np.mean(scores) + a.k * np.std(scores, ddof=1)); refs["thr"] = np.float32(thr)
np.savez(a.out, **refs); print(f"threshold = mean + {a.k:g} sd of {len(scores)} good scores = {thr:.2f} -> {a.out}")
