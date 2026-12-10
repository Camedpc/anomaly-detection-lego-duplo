"""References, thresholds and scores of the un-blurred fused maps (scripts/noblur_maps.py), for both backbones, and the
scans on which the two backbones disagree most.

    python scripts/noblur_eval.py --runs runs/noblur --data DATASET_DIR [--k 4]

Recipe of build_reference.py with no 3x3 mean: per colour x pose, mu = mean of the good scans' fused maps (texels seen in
3 or more), sd = spread of the leave-one-out residuals; each good scan is scored against the mean of the others; threshold
= mean + k sd of the good scores. The models are the published ones, so the good scans are in the PatchCore memory
(as in the deployed chain); only the reference is leave-one-out.
Writes RUNS/refs_noblur_<backbone>.npz (mu_*, sd_*, thr; mu1_* = same mean over texels seen in 1+ views, for figures), RUNS/scores_noblur.csv, RUNS/summary_noblur.json.
"""
import argparse, csv, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "duplo_anomaly"))
import verdict as V  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--runs", required=True); ap.add_argument("--data", required=True); ap.add_argument("--k", type=float, default=4.0); a = ap.parse_args()
BACK = ["wide_resnet50_2", "resnet18"]; runs = Path(a.runs)
meta = {r["scan_id"]: r for r in csv.DictReader(open(Path(a.data) / "metadata.csv"))}
D = {f.stem: dict(np.load(f)) for f in sorted(runs.glob("cap_*.npz"))}
rows = {s: dict(scan_id=s, colour=meta[s]["colour"], pose=meta[s]["pose"], label=meta[s]["label"]) for s in D}
summary = {}
for b in BACK:
    refs, gs = {}, []
    groups = {}
    for s, d in D.items(): groups.setdefault(f"{d['colour']}|{d['lie']}", []).append(s)
    for key, scans in groups.items():
        goods = [s for s in scans if meta[s]["label"] == "good"]
        G = np.array([D[s]["x_" + b] for s in goods]); n = np.isfinite(G).sum(0); tot = np.nansum(G, 0); mu = np.where(n >= 3, tot / np.maximum(n, 1), np.nan)
        loo = {s: np.where(n - np.isfinite(G[i]) >= 3, (tot - np.nan_to_num(G[i])) / np.maximum(n - np.isfinite(G[i]), 1), np.nan) for i, s in enumerate(goods)}
        sd = float(np.nanstd(np.array([G[i] - loo[s] for i, s in enumerate(goods)]))); refs["mu_" + key] = mu.astype(np.float32); refs["sd_" + key] = np.float32(sd)
        G1 = np.array([D[s]["x1_" + b] for s in goods]); n1 = np.isfinite(G1).sum(0)                      # figures only: texels seen in 1+ views
        refs["mu1_" + key] = np.where(n1 >= 3, np.nansum(G1, 0) / np.maximum(n1, 1), np.nan).astype(np.float32)
        for s in scans:
            z, sc = V.zscore_map(D[s]["x_" + b], loo.get(s, mu), sd, k=1); rows[s]["score_" + b] = round(sc, 3)
            if s in loo: gs.append(sc)
    thr = float(np.mean(gs) + a.k * np.std(gs, ddof=1)); refs["thr"] = np.float32(thr); np.savez(runs / f"refs_noblur_{b}.npz", **refs)
    g = np.array([r["score_" + b] for r in rows.values() if r["label"] == "good"]); d = np.array([r["score_" + b] for r in rows.values() if r["label"] != "good"])
    for r in rows.values(): r["verdict_" + b] = "defective" if r["score_" + b] > thr else "good"
    summary[b] = dict(threshold=round(thr, 2), good_max=round(float(g.max()), 2), good_mean=round(float(g.mean()), 2), defect_min=round(float(d.min()), 2), defect_median=round(float(np.median(d)), 2),
                      false_alarms=int((g > thr).sum()), goods=len(g), detected=int((d > thr).sum()), defective=len(d), auroc=round(float(np.mean(d[:, None] > g[None])), 4),
                      missed=[r["scan_id"] for r in rows.values() if r["label"] != "good" and r["score_" + b] <= thr], flagged_goods=[r["scan_id"] for r in rows.values() if r["label"] == "good" and r["score_" + b] > thr])
# disagreement: scores relative to each backbone's threshold, and texels hot in one map only
for s, r in rows.items():
    zz = {}
    for b in BACK:
        ref = np.load(runs / f"refs_noblur_{b}.npz"); key = f"{D[s]['colour']}|{D[s]['lie']}"; zz[b] = V.zscore_map(D[s]["x_" + b], ref["mu_" + key], float(ref["sd_" + key]), k=1)[0] / float(ref["thr"])
    both = np.isfinite(zz[BACK[0]]) & np.isfinite(zz[BACK[1]]); dz = np.where(both, zz["resnet18"] - zz["wide_resnet50_2"], np.nan)
    r["ratio_wide_resnet50_2"] = round(r["score_wide_resnet50_2"] / summary["wide_resnet50_2"]["threshold"], 3); r["ratio_resnet18"] = round(r["score_resnet18"] / summary["resnet18"]["threshold"], 3)
    r["r18_hot_only"] = round(float(np.nanmax(dz)), 3); r["wrn_hot_only"] = round(float(-np.nanmin(dz)), 3); r["disagree"] = r["verdict_resnet18"] != r["verdict_wide_resnet50_2"]
with open(runs / "scores_noblur.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(next(iter(rows.values())))); w.writeheader(); w.writerows(rows.values())
json.dump(summary, open(runs / "summary_noblur.json", "w"), indent=1); print(json.dumps(summary, indent=1))
print("\nlargest disagreements (score / threshold):")
for r in sorted(rows.values(), key=lambda r: -abs(r["ratio_resnet18"] - r["ratio_wide_resnet50_2"]))[:10]:
    print(f"  {r['scan_id']} {r['colour']:5s} {r['pose']:10s} {r['label']:9s} R18 {r['ratio_resnet18']:.2f} WRN {r['ratio_wide_resnet50_2']:.2f} hot only in R18 {r['r18_hot_only']:.2f} only in WRN {r['wrn_hot_only']:.2f}{'  DIFFERENT VERDICT' if r['disagree'] else ''}")
