"""Figure: the six faces of one brick unfolded (net), as a photo and as the fused anomaly map of each backbone.

    python scripts/make_nets.py --data DATASET_DIR --runs RUNS_DIR --scan SCAN_ID --bottom-from GOOD_SCAN_ID --out docs/figures/nets

RUNS_DIR/<scan>_<backbone>/ must hold what duplo_anomaly/verdict.py --backbone <backbone> --out ... writes
(poses.npz, fused_ratio.npy, verdict.json), for both backbones and both scans. The maps are the deployed ones: fused
ratio map -> z-score against the good-brick reference of that colour and pose (verdict_refs.npz) -> 3x3 mean.
A brick resting studs up never shows its bottom (hollow) face: for the illustration only, that face is taken from
--bottom-from (a good brick of the same colour resting studs down), in the photo and in both maps.
"""
import argparse, json, os, subprocess, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "duplo_anomaly"))
PHOTO_TEX = 4.0      # unfold6 samples one face per cv2.remap call: above ~5 texels per mm a face exceeds its 32767 limit

if len(sys.argv) > 1 and sys.argv[1] == "--photo-only":      # helper run in a separate process, with its own texel size
    os.environ["UNFOLD_TEX"] = str(PHOTO_TEX)
    import cv2, unfold6 as U  # noqa: E402
    from geometry import cam  # noqa: E402
    scan, run, out = sys.argv[2:5]; P = np.load(Path(run) / "poses.npz"); cap = cv2.VideoCapture(str(Path(scan) / "sweep_wrist.mp4")); imgs = []
    for _ in range(len(P["frame"])): ok, im = cap.read(); imgs.append(im if ok else None)
    photo, _, info = U.unfold(P, imgs, cam, None)
    seen = np.zeros(photo.shape[:2], bool)
    for f, (m, _, _) in U.FACES.items(): seen |= m
    np.savez_compressed(out, photo=photo, net=seen, unseen=(photo == 28).all(-1) & seen, hollow=U.FACES["hollow"][0]); sys.exit(0)

import verdict as V, unfold6 as U  # noqa: E402  (2 texels per mm, as the references)
import matplotlib  # noqa: E402
matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--runs", required=True); ap.add_argument("--scan", required=True)
ap.add_argument("--bottom-from", required=True); ap.add_argument("--out", required=True); ap.add_argument("--vmax", type=float, default=12.0); a = ap.parse_args()
BACK = [("resnet18", "ResNet-18"), ("wide_resnet50_2", "Wide ResNet-50-2")]
ref = np.load(ROOT / "duplo_anomaly" / "verdict_refs.npz"); thr = float(ref["thr"])
folder = lambda s: next(p for p in (Path(a.data) / "scans" / s, Path(a.data) / "extra" / s) if p.exists())


def zmap(scan, back):
    run = Path(a.runs) / f"{scan}_{back}"; v = json.load(open(run / "verdict.json")); key = f"{v['colour']}|{v['lie']}"
    return V.zscore_map(np.load(run / "fused_ratio.npy"), ref["mu_" + key], float(ref["sd_" + key]))[0], v


def photo(scan):
    run = Path(a.runs) / f"{scan}_wide_resnet50_2"; out = run / "net_photo.npz"
    if not out.exists(): subprocess.run([sys.executable, __file__, "--photo-only", str(folder(scan)), str(run), str(out)], check=True)
    return np.load(out)


HOL = U.FACES["hollow"][0]
maps = {}; info = {}
for back, _ in BACK:
    m, v = zmap(a.scan, back); m2, _ = zmap(a.bottom_from, back); m = m.copy(); m[HOL] = m2[HOL]; maps[back] = m; info[back] = v
P1, P2 = photo(a.scan), photo(a.bottom_from)
hol_hi = P1["hollow"]
ph = P1["photo"].copy(); ph[hol_hi] = P2["photo"][hol_hi]; unseen = P1["unseen"].copy(); unseen[hol_hi] = P2["unseen"][hol_hi]; net = P1["net"]

GREY, WHITE = np.array([0.85, 0.85, 0.85]), np.array([1.0, 1.0, 1.0])
img = ph[..., ::-1].astype(np.float32) / 255; img[unseen] = GREY; img[~net] = WHITE
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "dejavuserif", "font.size": 10})
H, W = img.shape[:2]; fig = plt.figure(figsize=(8.0, 3 * 8.0 * H / W * 1.05 + 0.9))
cmap = plt.get_cmap("inferno").copy()
rows = [("photo", img)] + [(b, maps[b]) for b, _ in BACK]
axes = [fig.add_axes([0.02, 1 - (i + 1) * 0.315, 0.86, 0.27]) for i in range(3)]
# face labels at the midpoint of a free edge (studs: inside, it has no free edge)
def labels(ax, w, h):
    R = {f: [r / (U.NX if k % 2 == 0 else U.NY) for k, r in enumerate(U.RECT[f])] for f in U.FACES}
    pos = {"B": ("right", "B"), "D": ("bottom", "D"), "C": ("left", "C"), "A": ("top", "A"), "hollow": ("top", "bottom (hollow)"), "studs": ("inside", "top (studs)")}
    for f, (side, name) in pos.items():
        x0, y0, x1, y1 = R[f]; xm, ym = (x0 + x1) / 2 * w, (y0 + y1) / 2 * h
        xy = {"top": (xm, y0 * h - 3), "bottom": (xm, y1 * h + 3), "left": (x0 * w - 3, ym), "right": (x1 * w + 3, ym), "inside": (xm, y0 * h + 0.06 * h)}[side]
        ha = {"left": "right", "right": "left"}.get(side, "center"); va = {"top": "bottom", "bottom": "top", "left": "center", "right": "center", "inside": "top"}[side]
        ax.text(*xy, name, ha=ha, va=va, fontsize=9, color="black", bbox=dict(facecolor="white", edgecolor="none", pad=0.5) if side == "inside" else None)
for i, (ax, (k, im)) in enumerate(zip(axes, rows)):
    if k == "photo":
        ax.imshow(img, interpolation="bilinear"); w, h = W, H
    else:
        z = np.clip(np.nan_to_num(im, nan=np.nan), 0, None); rgb = cmap(np.clip(z / a.vmax, 0, 1))[..., :3]
        rgb[np.isnan(im)] = GREY; rgb[~U.FACES["studs"][0] & ~np.any([U.FACES[f][0] for f in U.FACES], axis=0)] = WHITE
        ax.imshow(rgb, interpolation="bilinear"); h, w = im.shape
    ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]; labels(ax, w, h)
    v = info.get(k); cap = {"photo": "(a) texture (bottom face borrowed from a good brick, for illustration)",
                            "resnet18": f"(b) ResNet-18: fused anomaly map, score {v['score']:.1f}" if v else "",
                            "wide_resnet50_2": f"(c) Wide ResNet-50-2 (deployed): fused anomaly map, score {v['score']:.1f}" if v else ""}[k]
    ax.set_title(cap, fontsize=10, loc="left", pad=16)
cax = fig.add_axes([0.90, 1 - 3 * 0.315, 0.018, 2 * 0.315 - 0.045])
sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, a.vmax)); cb = fig.colorbar(sm, cax=cax)
cb.set_label("anomaly, in sd of good bricks"); cb.ax.axhline(thr, color="white", lw=2); cb.ax.axhline(thr, color="black", lw=0.8, ls="--")
cb.ax.text(-0.4, thr / a.vmax, f"threshold\n{thr:.2f}", transform=cb.ax.transAxes, va="center", ha="right", fontsize=8)
fig.savefig(a.out + ".png", dpi=220, bbox_inches="tight", facecolor="white"); fig.savefig(a.out + ".pdf", bbox_inches="tight", facecolor="white")
print("->", a.out + ".png", {b: round(info[b]["score"], 2) for b, _ in BACK})
