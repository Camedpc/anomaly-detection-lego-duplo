"""Per-frame anomaly maps of the two backbones (Wide ResNet-50-2 and ResNet-18) on the same frames, and their speed.

    python scripts/compare_backbones.py --data DATASET_DIR --models MODELS_DIR --out docs/figures/backbones \
        --scan cap_20261206_072323 --scan cap_20261206_071227 --scan cap_20261206_075024 [--frames 2] [--threads 4]

For each scan: the brick crops of one frame in 4 (same crop as in training) go through both OpenVINO models; the frames
shown are the ones where the Wide ResNet-50 map peaks highest (the same frames for both models). Each map is divided by
its own median over the brick pixels (so 1 = typical level of this brick in this frame, for either backbone) and drawn
on one fixed scale, 1 to 1.6 (--vmax). The maps are un-blurred: the output of the exported graph before Anomalib's
Gaussian (sigma 4), one value per 8 x 8 pixel patch, drawn without interpolation (duplo_anomaly/noblur.py). Writes <out>.png / .pdf and <out>.json (timings, peak ratios per frame).
"""
import argparse, csv, json, os, sys, time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "duplo_anomaly"))
import brick_crop as B, noblur  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--models", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--scan", action="append", required=True); ap.add_argument("--caption", action="append"); ap.add_argument("--frames", type=int, default=2)
ap.add_argument("--step", type=int, default=4); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--vmax", type=float, default=1.6); a = ap.parse_args()
import openvino as ov  # noqa: E402

meta = {r["scan_id"]: r for r in csv.DictReader(open(Path(a.data) / "metadata.csv"))}
BACK = ["wide_resnet50_2", "resnet18"]; NAME = {"wide_resnet50_2": "Wide ResNet-50-2", "resnet18": "ResNet-18"}
core = ov.Core(); core.set_property("CPU", {"INFERENCE_NUM_THREADS": a.threads})


def model(colour, back):
    d = Path(a.models) / f"{colour}_{back}"; return noblur.compile_noblur(d, a.threads), next(d.rglob("model.xml"))


def ratio(m, mask):
    return m / max(float(np.median(m[mask > 0])), 1e-6)


res = dict(threads=a.threads, step=a.step, scans={}); panels = []
for s in a.scan:
    r = meta[s]; idx, crops, masks, _, _ = B.read_crops(str(Path(a.data) / r["folder"] / "sweep_wrist.mp4"), "480", "mask", 256, a.step, hue=float(r["hue"]))
    maps = {}; info = dict(colour=r["colour"], pose=r["pose"], label=r["label"], frames=len(crops))
    for back in BACK:
        net, xml = model(r["colour"], back); net(np.zeros((1, 3, 256, 256), np.float32)); ts = []; ms = []
        for c in crops:
            x = np.ascontiguousarray((c[..., ::-1].astype(np.float32) / 255).transpose(2, 0, 1)[None]); t0 = time.perf_counter(); raw, _ = net(x); ts.append(time.perf_counter() - t0)
            ms.append(raw)
        maps[back] = ms; info[back] = dict(ms_per_frame_median=round(1000 * float(np.median(ts)), 1), model_mb=round(sum(f.stat().st_size for f in xml.parent.glob("model.*")) / 1e6, 1),
                                          peak_ratio=[round(float(ratio(m, k)[k > 0].max()), 2) for m, k in zip(ms, masks)])
        del net
    pick = np.argsort([-v for v in info["wide_resnet50_2"]["peak_ratio"]])[: a.frames]; info["frames_shown"] = [int(idx[i]) for i in pick]
    for i in pick: panels.append((s, r, int(idx[i]), crops[i], masks[i], {b: ratio(maps[b][i], masks[i]) for b in BACK}))
    res["scans"][s] = info; print(s, json.dumps({b: {k: v for k, v in info[b].items() if k != "peak_ratio"} for b in BACK}), flush=True)

import matplotlib  # noqa: E402
matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "dejavuserif", "font.size": 9})
n = len(panels); fig, ax = plt.subplots(n, 3, figsize=(5.2, 1.75 * n + 0.5), squeeze=False); VMIN, VMAX = 1.0, a.vmax
for row, (s, r, f, crop, mask, rm) in enumerate(panels):
    ax[row, 0].imshow(crop[..., ::-1], interpolation="nearest"); ax[row, 0].set_ylabel(f"{r['colour']}, {r['pose'].replace('_', ' ')}\n{r['label']}, frame {f}", fontsize=8)
    for j, b in enumerate(BACK):
        v = np.where(mask > 0, rm[b], np.nan); im = ax[row, j + 1].imshow(v, cmap="inferno", vmin=VMIN, vmax=VMAX, interpolation="nearest"); ax[row, j + 1].set_facecolor("white")
        ax[row, j + 1].text(4, 250, f"peak {np.nanmax(v):.2f}", color="black", fontsize=7, va="bottom", bbox=dict(facecolor="white", edgecolor="none", pad=1))
    for j in range(3): ax[row, j].set_xticks([]); ax[row, j].set_yticks([])
for j, t in enumerate(["(a) crop (model input)", "(b) Wide ResNet-50-2", "(c) ResNet-18"]): ax[0, j].set_title(t, fontsize=9)
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label("map / median of the map on the brick")
fig.savefig(a.out + ".png", dpi=200, bbox_inches="tight", facecolor="white"); fig.savefig(a.out + ".pdf", bbox_inches="tight")
json.dump(res, open(a.out + ".json", "w"), indent=1); print("->", a.out + ".png")
