"""Train one PatchCore model per brick colour with Anomalib's Engine on the good scans, and export it to OpenVINO.

    python scripts/train_patchcore.py --data DATASET_DIR --out models [--colour blue red beige green]
           [--backbone wide_resnet50_2] [--not-fold K] [--threads N]

Needs anomalib 2.8.0 (torch, timm; the wide_resnet50_2 ImageNet weights are downloaded by timm) plus onnx + openvino
for the export: pip install -r requirements-train.txt. Runs on CPU; about 4 to 13 min per colour on one thread.

Data: tight masked 256 px crops of the brick, cut by duplo_anomaly/brick_crop.py from the 640x480 wrist videos
(sweep_wrist.mp4), written as an Anomalib Folder dataset in a temporary folder:
good/ = one frame in 6 of every good scan of the colour (Anomalib keeps 10 % of them aside for its own test split),
defect/ = one frame in 10 of the defective scans of the colour, only used by Anomalib's test step, never in the memory.
--not-fold K leaves the good scans of fold K out (5-fold evaluation). The defective scans are never used for training.
Output: OUT/<colour>_<backbone>/export_openvino/weights/openvino/model.xml|bin, info.json, reference.npz
(a few crops with the torch model's maps, to check the exported model against).
"""
import argparse, csv, json, os, sys, tempfile, time, traceback, shutil
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "duplo_anomaly"))
ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--colour", nargs="+", default=["blue", "red", "beige", "green"]); ap.add_argument("--backbone", default="wide_resnet50_2")
ap.add_argument("--not-fold", type=int); ap.add_argument("--threads", type=int, default=1)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
TRAIN_STEP, TEST_STEP, BANK, SIZE = 6, 10, 6000, 256
os.environ.setdefault("OMP_NUM_THREADS", str(a.threads))
import cv2, numpy as np, torch
import brick_crop as B
torch.set_num_threads(a.threads); cv2.setNumThreads(1)


def run(colour, backbone):
    out = os.path.join(a.out, colour + "_" + backbone); os.makedirs(out, exist_ok=True); info = dict(colour=colour, backbone=backbone, torch=torch.__version__, crop=dict(loc=B.LOC, mode="mask", dilate=B.DILATE, pad=B.PAD, size=SIZE, source="sweep_wrist.mp4 640x480"))
    import anomalib; info["anomalib"] = anomalib.__version__
    scans = [r for r in csv.DictReader(open(os.path.join(a.data, "metadata.csv"))) if r["split"] == "evaluation" and r["colour"] == colour]
    if a.not_fold is not None: scans = [r for r in scans if not (r["label"] == "good" and r["fold"] == str(a.not_fold))]
    info["not_fold"] = a.not_fold; video = B.SOURCES["480"][0]
    data = tempfile.mkdtemp(prefix="duplo_ds_"); n = dict(good=0, defect=0); ref = []
    for s in scans:
        lab = "good" if s["label"] == "good" else "defect"; os.makedirs(os.path.join(data, lab), exist_ok=True)
        idx, crops, masks, geoms, _ = B.read_crops(os.path.join(a.data, s["folder"], video), "480", "mask", SIZE, TRAIN_STEP if lab == "good" else TEST_STEP, hue=float(s["hue"]))
        for i, c in zip(idx, crops): cv2.imwrite(os.path.join(data, lab, "%s_%04d.png" % (s["scan_id"], i)), c); n[lab] += 1
        ref += [(s["scan_id"], i, c, m) for i, c, m in zip(idx, crops, masks)][::max(1, len(idx) // 2)][:2]
    info["images"] = n; print("dataset", n, flush=True)
    from anomalib.data import Folder
    from anomalib.engine import Engine
    from anomalib.models import Patchcore
    from anomalib.deploy import ExportType
    from torchvision.transforms import v2
    kw = dict(backbone=backbone, layers=["layer2", "layer3"], coreset_sampling_ratio=min(1.0, BANK / float(n["good"] * 0.9 * 32 * 32)))
    try:   # the crops are already 256 px and tight: keep the whole crop (Anomalib's default cuts the centre 224)
        from anomalib.pre_processing import PreProcessor
        model = Patchcore(post_processor=False, pre_processor=PreProcessor(transform=v2.Compose([v2.Resize((SIZE, SIZE), antialias=True), v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])), **kw); info["pre"] = "resize 256, no centre crop"; info["maps"] = "raw PatchCore distances: no post-processing in the exported model"
    except Exception:
        info["pre_err"] = traceback.format_exc()[-400:]; model = Patchcore(**kw); info["pre"] = "anomalib default"
    dm = Folder(name="brick", root=data, normal_dir="good", abnormal_dir="defect", normal_split_ratio=0.1, train_batch_size=16, eval_batch_size=16, num_workers=0, seed=0)
    eng = Engine(default_root_dir=os.path.join(out, "run"), accelerator="cpu", devices=1, enable_progress_bar=False)
    t0 = time.time(); eng.fit(model=model, datamodule=dm); info["t_fit_s"] = round(time.time() - t0); print("fit done", info["t_fit_s"], "s", flush=True)
    try: info["bank"] = list(model.model.memory_bank.shape)
    except Exception: pass
    try: info["test"] = [{k2: float(v) for k2, v in r.items()} for r in eng.test(model=model, datamodule=dm)]
    except Exception: info["test_err"] = traceback.format_exc()[-600:]
    try:
        info["post"] = {k2: float(getattr(model.post_processor, k2)) for k2 in ("image_threshold", "pixel_threshold", "image_min", "image_max", "pixel_min", "pixel_max") if hasattr(model.post_processor, k2)}
    except Exception: info["post_err"] = traceback.format_exc()[-300:]
    for name, et in (("openvino", ExportType.OPENVINO),):
        try: info["export_" + name] = os.path.relpath(str(eng.export(model=model, export_type=et, export_root=os.path.join(out, "export_" + name))), out)
        except Exception: info["export_%s_err" % name] = traceback.format_exc()[-900:]
    if "export_openvino" not in info:
        try: eng.trainer.save_checkpoint(os.path.join(out, "model.ckpt")); info["ckpt"] = "saved because the export failed"
        except Exception: info["ckpt_err"] = traceback.format_exc()[-300:]
    try:   # reference: what the trained torch model gives on a few crops, to check the exported model against
        x = torch.from_numpy(np.stack([r[2] for r in ref])[..., ::-1].copy()).permute(0, 3, 1, 2).float() / 255.0; model.eval()
        with torch.no_grad(): o = model(x)
        g = lambda v: None if v is None else v.detach().float().cpu().numpy()
        np.savez_compressed(os.path.join(out, "reference.npz"), crops=np.stack([r[2] for r in ref]), masks=np.stack([r[3] for r in ref]), scan=np.array([r[0] for r in ref]), frame=np.array([r[1] for r in ref]),
                            **{k2: g(getattr(o, k2)) for k2 in ("anomaly_map", "pred_score", "pred_label") if getattr(o, k2, None) is not None})
    except Exception: info["ref_err"] = traceback.format_exc()[-600:]
    shutil.rmtree(os.path.join(out, "run"), ignore_errors=True); shutil.rmtree(data, ignore_errors=True)
    info["files"] = {os.path.relpath(os.path.join(d, f), out): os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(out) for f in fs}
    json.dump(info, open(os.path.join(out, "info.json"), "w"), indent=1); print(json.dumps({k2: (v if len(str(v)) < 300 else str(v)[-300:]) for k2, v in info.items()}), flush=True)


for c in a.colour:
    run(c, a.backbone)
