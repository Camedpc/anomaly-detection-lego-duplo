"""Figure: the six faces of one brick unfolded (net), as a photo and as the un-blurred fused anomaly map of each backbone.

    python scripts/make_nets.py --data DATASET_DIR --noblur runs/noblur --poses POSES_DIR --scan SCAN_ID --donor GOOD_SCAN_ID --out docs/figures/nets

The maps come from scripts/noblur_maps.py and scripts/noblur_eval.py: per-frame PatchCore maps without Anomalib's
Gaussian, fused per texel (25th percentile over the views, divided by the brick's median), z-score against the good
bricks of the same colour and pose, no 3 x 3 mean, drawn texel by texel (no interpolation).
To fill the whole net, for the illustration only:
- texels seen in 1 to 4 views (the chain needs 5) are fused over the views they have (x1_*, against the mean of the good
  bricks' maps fused the same way, mu1_*); the caption must say which faces this concerns (printed below);
- texels never seen (the face the brick rests on) are taken from --donor, a good brick of the same colour resting
  another way, in the photo and in both maps (z against the donor's own colour|pose reference);
- the photo's few texels hidden behind studs are filled from their neighbours (cv2.inpaint).
POSES_DIR/<scan>/poses.npz: the brick poses (written by poses_any.py; noblur_maps.py keeps its own in runs/noblur/poses).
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
    scan, poses, out = sys.argv[2:5]; P = np.load(Path(poses) / "poses.npz"); cap = cv2.VideoCapture(str(Path(scan) / "sweep_wrist.mp4")); imgs = []
    for _ in range(len(P["frame"])): ok, im = cap.read(); imgs.append(im if ok else None)
    photo, _, info = U.unfold(P, imgs, cam, None)
    seen = np.zeros(photo.shape[:2], bool); fm = {}
    for f, (m, _, _) in U.FACES.items(): seen |= m; fm[f] = m
    np.savez_compressed(out, photo=photo, net=seen, unseen=(photo == 28).all(-1) & seen, **{"face_" + f: m for f, m in fm.items()}); sys.exit(0)

import cv2, verdict as V, unfold6 as U  # noqa: E402  (2 texels per mm, as the references)
import matplotlib  # noqa: E402
matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--noblur", required=True); ap.add_argument("--poses", required=True)
ap.add_argument("--scan", required=True); ap.add_argument("--donor", required=True); ap.add_argument("--out", required=True); ap.add_argument("--vmax", type=float, default=12.0)
ap.add_argument("--subtitle", action="append", default=[], help="extra text after the (b) / (c) titles, in that order"); a = ap.parse_args()
BACK = [("resnet18", "ResNet-18"), ("wide_resnet50_2", "Wide ResNet-50-2 (deployed)")]
NB = Path(a.noblur); FACE_NAME = {"studs": "top (studs)", "hollow": "bottom (hollow)", "A": "wall A", "B": "wall B", "C": "wall C", "D": "wall D"}
folder = lambda s: next(p for p in (Path(a.data) / "scans" / s, Path(a.data) / "extra" / s) if p.exists())
scores = {r["scan_id"]: r for r in __import__("csv").DictReader(open(NB / "scores_noblur.csv"))}


def face_map(scan, back):
    """z map (NY, NX) of a scan: strict texels (5+ views) as the chain, relaxed ones (1-4 views) against mu1; and its view counts on the layout."""
    d = np.load(NB / f"{scan}.npz"); ref = np.load(NB / f"refs_noblur_{back}.npz"); key = f"{d['colour']}|{d['lie']}"; sd = float(ref["sd_" + key])
    n = d["n_" + back]; z = np.where(n >= 5, (d["x_" + back] - ref["mu_" + key]) / sd, (d["x1_" + back] - ref["mu1_" + key]) / sd)
    return V.zscore_map(z, np.zeros_like(z), 1.0, k=1)[0], V.zscore_map(n.astype(np.float32), np.zeros_like(z), 1.0, k=1)[0], float(ref["thr"])


def photo(scan):
    out = NB / "photo" / f"{scan}.npz"; out.parent.mkdir(exist_ok=True)
    if not out.exists(): subprocess.run([sys.executable, __file__, "--photo-only", str(folder(scan)), str(Path(a.poses) / scan), str(out)], check=True)
    return np.load(out)


maps, thr, report = {}, {}, {}
for back, _ in BACK:
    z, n, thr[back] = face_map(a.scan, back); zd, nd, _ = face_map(a.donor, back)
    never = np.isnan(z) & ~np.isnan(zd); z = np.where(never, zd, z); maps[back] = z
    if back == "wide_resnet50_2":                                   # which faces are relaxed / borrowed (same in both backbones: same views)
        for f, (m, _, _) in U.FACES.items():
            seen = m & np.isfinite(n) & (n > 0); report[f] = dict(texels=int(m.sum()), strict=round(float((m & (n >= 5)).sum() / m.sum()), 3),
                                                                    relaxed=round(float((seen & (n < 5)).sum() / m.sum()), 3), borrowed=round(float((m & never).sum() / m.sum()), 3),
                                                                    views_max=int(np.nanmax(np.where(m, n, 0))), left_grey=round(float((m & np.isnan(z)).sum() / m.sum()), 3))
    report[back] = dict(score_strict=float(scores[a.scan]["score_" + back]), threshold=round(thr[back], 2), map_max=round(float(np.nanmax(z)), 2),
                        borrowed_max=round(float(np.nanmax(np.where(never, z, np.nan))), 2) if never.any() else None)
P1, P2 = photo(a.scan), photo(a.donor)
ph = P1["photo"].copy(); unseen = P1["unseen"].copy(); take = unseen & ~P2["unseen"]; ph[take] = P2["photo"][take]; unseen &= ~take
ph = cv2.inpaint(ph, (unseen & P1["net"]).astype(np.uint8), 3, cv2.INPAINT_TELEA); report["photo"] = dict(borrowed=round(float(take.sum() / P1["net"].sum()), 3), inpainted=round(float(unseen.sum() / P1["net"].sum()), 4))
for f in U.FACES: report[f]["photo_borrowed"] = round(float((take & P1["face_" + f]).sum() / P1["face_" + f].sum()), 3)
net = P1["net"]

WHITE = np.array([1.0, 1.0, 1.0]); GREY = np.array([0.85, 0.85, 0.85])
img = ph[..., ::-1].astype(np.float32) / 255; img[~net] = WHITE
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "dejavuserif", "font.size": 10})
H, W = img.shape[:2]; fig = plt.figure(figsize=(8.0, 3 * 8.0 * H / W * 1.05 + 0.9))
cmap = plt.get_cmap("inferno").copy()
rows = [("photo", img)] + [(b, maps[b]) for b, _ in BACK]
axes = [fig.add_axes([0.02, 1 - (i + 1) * 0.315, 0.86, 0.27]) for i in range(3)]


def labels(ax, w, h):      # face labels at the midpoint of a free edge (studs: inside, it has no free edge)
    R = {f: [r / (U.NX if k % 2 == 0 else U.NY) for k, r in enumerate(U.RECT[f])] for f in U.FACES}
    pos = {"B": ("right", "B"), "D": ("bottom", "D"), "C": ("left", "C"), "A": ("top", "A"), "hollow": ("top", "bottom (hollow)"), "studs": ("inside", "top (studs)")}
    for f, (side, name) in pos.items():
        x0, y0, x1, y1 = R[f]; xm, ym = (x0 + x1) / 2 * w, (y0 + y1) / 2 * h
        xy = {"top": (xm, y0 * h - 3), "bottom": (xm, y1 * h + 3), "left": (x0 * w - 3, ym), "right": (x1 * w + 3, ym), "inside": (xm, y0 * h + 0.06 * h)}[side]
        ha = {"left": "right", "right": "left"}.get(side, "center"); va = {"top": "bottom", "bottom": "top", "left": "center", "right": "center", "inside": "top"}[side]
        ax.text(*xy, name, ha=ha, va=va, fontsize=9, color="black", bbox=dict(facecolor="white", edgecolor="none", pad=0.5) if side == "inside" else None)


sub = dict(zip([b for b, _ in BACK], a.subtitle))
for ax, (k, im) in zip(axes, rows):
    if k == "photo":
        ax.imshow(img, interpolation="nearest"); w, h = W, H
    else:
        rgb = cmap(np.clip(np.nan_to_num(im, nan=0) / a.vmax, 0, 1))[..., :3]; inside = np.any([U.FACES[f][0] for f in U.FACES], axis=0)
        rgb[np.isnan(im) & inside] = GREY; rgb[~inside] = WHITE; ax.imshow(rgb, interpolation="nearest"); h, w = im.shape
    ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]; labels(ax, w, h)
    name = dict(BACK).get(k); t = "(a) texture" if k == "photo" else f"({'b' if k == 'resnet18' else 'c'}) {name}: un-blurred fused map, score {report[k]['score_strict']:.2f}"
    ax.set_title(t + (f" {sub[k]}" if k in sub else ""), fontsize=10, loc="left", pad=16)
cax = fig.add_axes([0.90, 1 - 3 * 0.315, 0.018, 2 * 0.315 - 0.045])
sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, a.vmax)); cb = fig.colorbar(sm, cax=cax); cb.set_label("anomaly, in sd of good bricks")
for back, short in (("resnet18", "R18"), ("wide_resnet50_2", "WRN")):
    cb.ax.axhline(thr[back], color="white", lw=2); cb.ax.axhline(thr[back], color="black", lw=0.8, ls="--")
lo, hi = sorted(thr.values()); same = abs(hi - lo) < 0.25
if same: cb.ax.text(-0.4, hi / a.vmax, "thresholds\n" + "\n".join(f"{n} {v:.2f}" for v, n in sorted(((thr["resnet18"], "R18"), (thr["wide_resnet50_2"], "WRN")), reverse=True)), transform=cb.ax.transAxes, va="center", ha="right", fontsize=8)
else:
    for back, short in (("resnet18", "R18"), ("wide_resnet50_2", "WRN")):
        cb.ax.text(-0.4, thr[back] / a.vmax, f"{short} threshold {thr[back]:.2f}", transform=cb.ax.transAxes, va="center", ha="right", fontsize=8)
fig.savefig(a.out + ".png", dpi=220, bbox_inches="tight", facecolor="white"); fig.savefig(a.out + ".pdf", bbox_inches="tight", facecolor="white")
json.dump(dict(scan=a.scan, donor=a.donor, **report), open(a.out + ".json", "w"), indent=1); print("->", a.out + ".png"); print(json.dumps(report, indent=1))
