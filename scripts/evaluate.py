"""Count detections and false alarms.

    python scripts/evaluate.py --published
        recomputes the headline table from results/fold_honest_scores.csv and results/thresholds.json
        (the scores of the 5-fold evaluation: each good scan scored once, by the fold model that never saw it;
        each defective scan scored by all five fold models).

    python scripts/evaluate.py --runs OUT_DIR --data DATASET_DIR [--threshold 5.93]
        reads OUT_DIR/<scan_id>/verdict.json written by scripts/run_verdicts.py (or duplo_anomaly/verdict.py --out)
        and compares the verdicts with the labels of DATASET_DIR/metadata.csv.
"""
import argparse, csv, json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def published():
    thr = json.load(open(ROOT / "results" / "thresholds.json"))["threshold_per_fold"]
    rows = list(csv.DictReader(open(ROOT / "results" / "fold_honest_scores.csv")))
    goods = [r for r in rows if r["label"] == "good"]; defects = [r for r in rows if r["label"] == "defective"]
    fa = [r["scan_id"] for r in goods if float(r["score"]) > thr[int(r["model_fold"])]]
    hit = defaultdict(list)
    for r in defects: hit[r["scan_id"]].append(float(r["score"]) > thr[int(r["model_fold"])])
    all5 = sum(all(v) for v in hit.values()); four = sum(sum(v) >= 4 for v in hit.values()); items = sum(sum(v) for v in hit.values())
    print(f"good scans flagged (false alarms): {len(fa)} / {len(goods)}")
    print(f"defective scans detected by all 5 fold models: {all5} / {len(hit)}")
    print(f"defective scans detected by at least 4 of 5: {four} / {len(hit)}")
    print(f"defect items (scan x fold model) detected: {items} / {sum(len(v) for v in hit.values())}")
    print("missed by at least one model:", sorted(s for s, v in hit.items() if not all(v)))
    return dict(false_alarms=len(fa), goods=len(goods), detected_all5=all5, defective=len(hit), items=items)


def runs(out, data, threshold=None):
    meta = {r["scan_id"]: r for r in csv.DictReader(open(Path(data) / "metadata.csv"))}
    n = defaultdict(int); rows = []
    for f in sorted(Path(out).glob("*/verdict.json")):
        v = json.load(open(f)); m = meta.get(v.get("scan", f.parent.name))
        if m is None: continue
        verdict = v.get("verdict", "unknown")
        if threshold is not None and isinstance(v.get("score"), (int, float)) and verdict != "unknown": verdict = "defect" if v["score"] > threshold else "good"
        n[(m["label"], verdict)] += 1; rows.append((m["scan_id"], m["label"], verdict, v.get("score")))
    g = sum(v for (l, _), v in n.items() if l == "good"); d = sum(v for (l, _), v in n.items() if l == "defective")
    print(f"good scans: {g}, flagged {n[('good', 'defect')]}, unknown {n[('good', 'unknown')]}")
    print(f"defective scans: {d}, detected {n[('defective', 'defect')]}, missed {n[('defective', 'good')]}, unknown {n[('defective', 'unknown')]}")
    for s, l, v, sc in rows:
        if (l == "good") != (v == "good"): print("  ", s, l, "->", v, sc)
    return dict(n)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--published", action="store_true"); ap.add_argument("--runs"); ap.add_argument("--data"); ap.add_argument("--threshold", type=float)
    a = ap.parse_args()
    if a.published or not a.runs: published()
    else: runs(a.runs, a.data, a.threshold)
