r"""From a recorded scan to a verdict on the brick: good or defective, and where. One command, nothing known beforehand.

    python verdict.py SCAN_DIR [--models DIR] [--backbone wide_resnet50_2|resnet18] [--step 2] [--out DIR]
    -> SCAN_DIR/verdict.json, verdict.png  (also poses.npz, poses.json, poses_sheet.jpg, heat_verdict.npz)

Needs OpenVINO. SCAN_DIR is one scan folder of the dataset (sweep_wrist.mp4, sweep_states.npy, plan.json, place/log.json); always the recorded file, never live frames.

Steps
  1. colour: the hue the brick finder measured (place/log.json), named blue / red / beige / green;
  2. poses_any.py: how the brick lies and where its faces are in every frame;
  3. the PatchCore model of that colour (MODELS/<colour>_<backbone>/, exported by scripts/train_patchcore.py)
     gives an anomaly map of one frame in STEP, on the crop cut by brick_crop.py (same crop as in training);
  4. every map is put on the brick's six faces; per texel, 25th percentile over the views that saw it (5 or more): a mark on
     the plastic stays, a reflection moves and fades;
  5. the fused map is divided by its own median, compared with the mean map of good bricks of that colour and lie
     (verdict_refs.npz: mean, spread, one threshold for every colour), smoothed over 1.5 mm; score = its highest value;
  6. defective if score > threshold.
verdict.json: verdict ("good" / "defect"), score, threshold, colour, hue, lie, sure (False when up/down could not be decided),
face and place (mm on the unfolded layout) of the hottest spot, views, seconds per step.
"""
import argparse, json, os, sys, time
from pathlib import Path
os.environ["UNFOLD_TEX"] = "2.0"       # the references were built at 2 texels per mm
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(HERE)); sys.dont_write_bytecode = True
import cv2, numpy as np
import brick_colour, brick_crop as B, geometry as common, poses_any as PA, unfold6 as U
FN = list(U.FACES); OFF = np.cumsum([0] + [len(U.PTS[f]) for f in FN]); T = int(OFF[-1])
IY, IX = [np.concatenate([np.nonzero(U.FACES[f][0])[j] for f in FN]) for j in (0, 1)]; FACE = np.concatenate([np.full(len(U.PTS[f]), i) for i, f in enumerate(FN)])


def heat_maps(scan, model_dir, hue, step):
    """Anomaly map (64 x 64) of one frame in `step`, with the crop's place in the 640x480 frame."""
    import openvino as ov
    xml = next(Path(model_dir).rglob("model.xml")); net = ov.Core().compile_model(str(xml), "CPU")
    names = [o.get_any_name() if o.get_names() else str(k) for k, o in enumerate(net.outputs)]; im = next((k for k, n in enumerate(names) if "anomaly_map" in n), len(names) - 1)
    idx, crops, masks, geoms, miss = B.read_crops(str(Path(scan) / "sweep_wrist.mp4"), "480", "mask", 256, step, hue=hue); maps = []
    for c in crops:
        o = net(np.ascontiguousarray((c[..., ::-1].astype(np.float32) / 255).transpose(2, 0, 1)[None])); maps.append(cv2.resize(np.asarray(o[im]).reshape(256, 256), (64, 64), interpolation=cv2.INTER_AREA))
    return dict(maps=np.array(maps, np.float32), frame=np.array(idx), geom=np.array([[g["cx"], g["cy"], g["side"]] for g in geoms], np.float32)), miss


def on_faces(P, imgs, H):
    """heat (views, texels), nan where the texel is not seen in that view; views = frames with a map and a pose that fits."""
    fit = P["fit"]; hrow = {int(f): i for i, f in enumerate(H["frame"])}; grip = np.zeros((480, 640), np.uint8); cv2.fillPoly(grip, [U.GRIPPER_POLY], 1)
    views = [k for k in range(len(fit)) if imgs[k] is not None and fit[k] >= U.MIN_FIT and k in hrow]; heat = np.full((len(views), T), np.nan, np.float32)
    for v, k in enumerate(views):
        R, t = P["R"][k], P["t"][k]; c = -R.T @ t; m = H["maps"][hrow[k]]; cx, cy, sd = H["geom"][hrow[k]]
        for i, f in enumerate(FN):
            p = U.PTS[f]; w = c - p; cosv = (w @ np.array(U.FACES[f][1], float)) / np.linalg.norm(w, axis=1)
            if np.degrees(np.arcsin(np.clip(np.median(cosv), -1, 1))) < U.MIN_ANG: continue
            px = common.cam.project(p @ R.T + t); x, y = px[:, 0].astype(np.float32), px[:, 1].astype(np.float32); xi, yi = np.clip(np.round(x).astype(int), 0, 639), np.clip(np.round(y).astype(int), 0, 479)
            good = (x >= 1) & (x < 638) & (y >= 1) & (y < 478) & (grip[yi, xi] == 0) & (cosv > np.sin(np.radians(U.MIN_ANG)))
            if f == "studs": good[~U.ONS] &= ~U.hidden_by_stud(p[~U.ONS], c)
            hv = cv2.remap(m, ((x - (cx - sd / 2)) / sd * 64 - 0.5)[None], ((y - (cy - sd / 2)) / sd * 64 - 0.5)[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"))[0]
            hv[~good] = np.nan; heat[v, OFF[i]:OFF[i + 1]] = np.round(hv * 1000) / 1000      # same rounding as the stacks the references were built from
    return heat, views


def fused_ratio(heat):
    """Per texel, 25th percentile over the views that saw it (5 or more), divided by the brick's own median. (T,), nan = not seen."""
    ok = np.isfinite(heat).sum(0) >= U.MIN_VIEWS; x = np.full(T, np.nan, np.float32)
    if ok.any(): x[ok] = np.nanpercentile(heat[:, ok], 25, axis=0)
    return x / np.nanmedian(x)


def zscore_map(x, mu, sd, k=3):
    """(x - mu) / sd put on the unfolded layout and averaged over k x k texels -> face map (NY, NX; nan = not seen), score = its highest value."""
    z = (x - mu) / sd; m = np.zeros((U.NY, U.NX), np.float32); w = np.zeros((U.NY, U.NX), np.float32); f = np.isfinite(z)
    m[IY[f], IX[f]] = z[f]; w[IY[f], IX[f]] = 1; a, b = cv2.blur(m, (k, k)), cv2.blur(w, (k, k)); out = np.where((w > 0) & (b > 0.3), a / np.maximum(b, 1e-6), np.nan)
    return out, (float(np.nanmax(out)) if np.isfinite(out).any() else float("nan"))


def fuse(heat, mu, sd, k=3):
    """-> face map (NY, NX; nan = not seen), in spreads of the good bricks above a good brick; score = its highest value."""
    return zscore_map(fused_ratio(heat), mu, sd, k)


def picture(photo, fmap, thr, peak, text):
    s = 4; ph = cv2.resize(photo, (U.NX * s, U.NY * s), interpolation=cv2.INTER_LINEAR); a = np.clip(np.nan_to_num(fmap, nan=0) / (1.5 * thr), 0, 1)
    hm = cv2.applyColorMap((255 * cv2.resize(a, (U.NX * s, U.NY * s), interpolation=cv2.INTER_NEAREST)).astype(np.uint8), cv2.COLORMAP_INFERNO); hm[cv2.resize(np.isnan(fmap).astype(np.uint8), (U.NX * s, U.NY * s), interpolation=cv2.INTER_NEAREST) > 0] = 28
    for im in (ph, hm):
        if peak is not None: cv2.circle(im, (int(peak[0] * s + s / 2), int(peak[1] * s + s / 2)), 22, (255, 255, 255), 2)
    out = np.vstack([np.full((44, 2 * U.NX * s, 3), 20, np.uint8), np.hstack([ph, hm])]); cv2.putText(out, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def run(scan, models, backbone="wide_resnet50_2", step=2, out=None, log=print, heat_file=None, refs=None):
    scan = Path(scan); out = Path(out) if out else scan; out.mkdir(parents=True, exist_ok=True); tm = {}; t0 = time.time()
    r = PA.run(scan, out, log=lambda *a: None)
    if r is None:
        res = dict(scan=scan.name, verdict="unknown", reason="the brick was not found in enough frames"); json.dump(res, open(out / "verdict.json", "w"), indent=1); log(res["reason"]); return res
    D, imgs, info = r; P = np.load(out / "poses.npz"); tm["poses"] = round(time.time() - t0, 1)
    hue = float(P["hue"]); lie = str(P["lie"]); ref = np.load(refs or HERE / "verdict_refs.npz"); known = {k[3:].split("|")[0] for k in ref.files if k.startswith("mu_")}
    colour = min((n for n in brick_colour.NAMES if n[0] in known), key=lambda n: brick_colour.hd(hue, n[1]))[0]      # the nearest colour we have a model for (a beige brick can read as "yellow")
    sure = bool(json.load(open(out / "poses.json")).get("sure", True)) if (out / "poses.json").exists() else True
    key = f"{colour}|{lie}"; res = dict(scan=scan.name, colour=colour, hue=round(hue, 1), lie=lie, sure=sure, backbone=backbone, step=step)
    mdir = Path(models) / f"{colour}_{backbone}"
    if not (mdir.exists() or heat_file):
        res.update(verdict="unknown", reason=f"no model for a {colour} brick"); json.dump(res, open(out / "verdict.json", "w"), indent=1); log(res["reason"]); return res
    t0 = time.time(); H, miss = (dict(np.load(heat_file)), 0) if heat_file else heat_maps(scan, mdir, hue, step); H["maps"] = H["maps"].astype(np.float32); np.savez_compressed(out / "heat_verdict.npz", **H); tm["maps"] = round(time.time() - t0, 1)
    t0 = time.time(); heat, views = on_faces(P, imgs, H); x = fused_ratio(heat); np.save(out / "fused_ratio.npy", x)      # fused_ratio.npy: what scripts/build_reference.py reads
    if "mu_" + key not in ref.files:
        res.update(verdict="unknown", reason=f"no reference for a {colour} brick lying {lie}", views=len(views)); json.dump(res, open(out / "verdict.json", "w"), indent=1); log(res["reason"]); return res
    thr = float(ref["thr"])
    fmap, score = zscore_map(x, ref["mu_" + key], float(ref["sd_" + key])); tm["faces"] = round(time.time() - t0, 1)
    peak = None; where = None
    if np.isfinite(score):
        iy, ix = np.unravel_index(np.nanargmax(fmap), fmap.shape); peak = (int(ix), int(iy)); face = next((f for f in FN if U.FACES[f][0][iy, ix]), None); where = dict(face=face, x_mm=round(float(U.X[iy, ix]), 1), y_mm=round(float(U.Y[iy, ix]), 1))
    verdict = "unknown" if not np.isfinite(score) or len(views) < 20 else ("defect" if score > thr else "good")
    res.update(verdict=verdict, score=round(score, 2), threshold=round(thr, 2), hottest=where, views=len(views), frames_scored=int(len(H["frame"])), frames_without_brick=int(miss), seconds=tm)
    photo = cv2.resize(cv2.imread(str(out / "flat_photo.png")), (U.NX, U.NY)) if (out / "flat_photo.png").exists() else U.unfold(P, imgs, common.cam, None)[0]
    cv2.imwrite(str(out / "verdict.png"), picture(photo, fmap, thr, peak, f"{verdict.upper()}   score {score:.1f} / threshold {thr:.1f}   {colour}, {lie}" + ("" if sure else " (up/down not sure)")))
    json.dump(res, open(out / "verdict.json", "w"), indent=1); log(json.dumps(res)); return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("scan"); ap.add_argument("--models", default=str(ROOT / "models")); ap.add_argument("--backbone", default="wide_resnet50_2")
    ap.add_argument("--step", type=int, default=2); ap.add_argument("--out"); ap.add_argument("--heat", help="test: use this heat file (maps, frame, geom) instead of running the model")
    ap.add_argument("--refs", help="good-brick references and threshold (default: verdict_refs.npz next to this file)"); a = ap.parse_args(); run(a.scan, a.models, a.backbone, a.step, a.out, heat_file=a.heat, refs=a.refs)
