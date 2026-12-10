"""Un-blurred fused maps of many scans, for both backbones (no Gaussian on the per-frame maps; see duplo_anomaly/noblur.py).

    python scripts/noblur_maps.py --data DATASET_DIR --models MODELS_DIR --out runs/noblur [--poses DIR] [--step 2] [--scan ID ...]

For each scan: brick poses (DIR/<scan>/poses.npz if given, else computed by poses_any.py and saved in OUT/poses/<scan>/),
crops of one frame in STEP, the per-frame 64 x 64 maps of each backbone without the blur, projected on the six faces
(views with a good pose fit), fused per texel (25th percentile over 5 or more views) and divided by the brick's median.
Writes OUT/<scan>.npz: x_<backbone> (fused ratio map, texels), views_<backbone>, colour, lie; and for figures only
n_<backbone> (views per texel) and x1_<backbone> (same fusion over texels seen in 1 view or more). Skips scans already done.
Then scripts/noblur_eval.py builds references and thresholds and scores them with no 3x3 mean.
"""
import argparse, csv, sys, time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "duplo_anomaly"))
import verdict as V, brick_crop as B, brick_colour, noblur, poses_any as PA  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--models", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--poses"); ap.add_argument("--step", type=int, default=2); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--scan", nargs="*")
ap.add_argument("--split", default="evaluation"); a = ap.parse_args()
BACK = ["wide_resnet50_2", "resnet18"]; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
rows = [r for r in csv.DictReader(open(Path(a.data) / "metadata.csv")) if (a.split == "all" or r["split"] == a.split) and (not a.scan or r["scan_id"] in a.scan)]
nets = {}
for i, r in enumerate(rows):
    s = r["scan_id"]; f = out / f"{s}.npz"
    if f.exists(): continue
    t0 = time.time(); scan = Path(a.data) / r["folder"]
    pdir = Path(a.poses) / s if a.poses and (Path(a.poses) / s / "poses.npz").exists() else out / "poses" / s
    if not (pdir / "poses.npz").exists(): PA.run(scan, pdir, log=lambda *x: None)
    P = np.load(pdir / "poses.npz"); cap = cv2.VideoCapture(str(scan / "sweep_wrist.mp4")); imgs = []
    for _ in range(len(P["frame"])): ok, im = cap.read(); imgs.append(im if ok else None)
    hue = float(P["hue"]); colour = min((n for n in brick_colour.NAMES if n[0] != "yellow"), key=lambda n: brick_colour.hd(hue, n[1]))[0]
    idx, crops, masks, geoms, _ = B.read_crops(str(scan / "sweep_wrist.mp4"), "480", "mask", 256, a.step, hue=hue)
    geom = np.array([[g["cx"], g["cy"], g["side"]] for g in geoms], np.float32); res = dict(colour=colour, lie=str(P["lie"]), frames=np.array(idx))
    for b in BACK:
        key = (colour, b)
        if key not in nets: nets[key] = noblur.compile_noblur(Path(a.models) / f"{colour}_{b}", a.threads)
        maps = []
        for c in crops:
            raw, _ = nets[key]((c[..., ::-1].astype(np.float32) / 255).transpose(2, 0, 1)[None])
            maps.append(cv2.resize(raw, (64, 64), interpolation=cv2.INTER_AREA))       # 8 x 8 blocks -> 2 x 2 texels: still unsmoothed
        H = dict(maps=np.array(maps, np.float32), frame=np.array(idx), geom=geom)
        heat, views = V.on_faces(P, imgs, H); res["x_" + b] = x = V.fused_ratio(heat); res["views_" + b] = len(views)
        n = np.isfinite(heat).sum(0); res["n_" + b] = n.astype(np.int16); x1 = np.full_like(x, np.nan)      # relaxed version, for figures only:
        if (n >= 1).any(): x1[n >= 1] = np.nanpercentile(heat[:, n >= 1], 25, axis=0)                       # texels seen in 1 view or more,
        res["x1_" + b] = x1 / np.nanmedian(np.where(n >= 5, x1, np.nan))                                      # same normalisation as x
    np.savez_compressed(f, **res); print(f"[{i + 1}/{len(rows)}] {s} {colour} {res['lie']} {r['label']}: {time.time() - t0:.0f} s", flush=True)
