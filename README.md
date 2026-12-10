# Anomaly detection on LEGO DUPLO bricks

[![A defect found on a red brick: texture of the brick (left) and fused anomaly map (right). Click to play the video.](docs/figures/header.jpg)](https://github.com/Camedpc/anomaly-detection-lego-duplo/releases/download/v1.0/robotx_publication.mp4)

https://github.com/user-attachments/assets/6652ade0-25a5-4cfb-adf8-5109cadafc25

Presentation video (76 s, with voice-over). If the player does not show, the full-quality file is in the release: [robotx_publication.mp4](https://github.com/Camedpc/anomaly-detection-lego-duplo/releases/download/v1.0/robotx_publication.mp4).

Anomaly detection on LEGO DUPLO for Intel Physical AI Hackathon in Zurich, by the Robot'X team from École polytechnique.

Not affiliated with, endorsed or sponsored by the LEGO Group. LEGO and DUPLO are trademarks of the LEGO Group.

## What it does

A camera on the wrist of an SO-101 robot arm turns around a 2x2 DUPLO brick (about 7 s, 200 frames) and the code
says whether the brick is good or defective, and where the defect is. It relies on mapping over time anomalies detected
by the PatchCore algorithm from the Anomalib library. The feature extractor is a pre-trained Wide ResNet-50 CNN. The
reference was built from 61 scans of normal LEGO bricks (4 colours, 3 poses), sampling one frame in 6. A point of the
brick is considered an anomaly when its anomaly score exceeds a threshold on more than 75% of the frames.

The same project also fine-tuned two π0.5 VLA models by imitation learning for the SO-101 arm: the first one flips the
brick to inspect hidden faces, the second puts the brick in a plate described by a sentence in English. They were
trained with Intel's Physical AI Studio on MODAL (NVIDIA A100 80 GB) and run on an HP laptop with Intel Core Ultra X9
388H (Intel Arc B390 GPU). This repository holds the anomaly detection part only.

## Results

99 scans recorded on 2026-12-06: 61 good bricks and 38 defective ones (black tape, marker strokes, white patches),
4 colours x 3 resting poses. 5-fold evaluation at the scan level: each good scan is held out once and scored by models,
a good-brick reference and a threshold that never saw it; each defective scan is scored by the five fold models.
One threshold for all colours and poses: mean + 4 sd of the scores of the good scans of the other folds (5.37 to 6.18).

| | result |
|---|---|
| defective scans detected by all five fold models | **36 / 38** (94.7 %, 95 % CI 82.3-99.4 %) |
| defective scans detected by at least four of five | 37 / 38 |
| good scans flagged (false alarms) | **0 / 61** (rate below 4.8 %, one-sided 95 %) |
| defect items (scan x fold model) detected | 184 / 190 |
| good scans recorded earlier, never used anywhere, published models | 10 / 10 judged good |

Missed: a thin tape sliver between the studs of a blue brick lying on its side (missed by all five models: good bricks
on their side also respond there), and marker lines along the edges of a red brick on its side (missed by one model).

Read these numbers with care: there is one recording campaign (same table, camera and light); the fusion rule, the
percentile and k = 4 were chosen after looking at these same 99 scans; the shipped threshold 5.93 is mean + 4 sd of
the same 61 good scans (the fold-honest thresholds above give the same errors). n = 61 and 38 give wide intervals.
`python scripts/evaluate.py --published` recomputes the table from the per-scan scores in `results/`.

![Scan scores against the threshold, and detection at each stage of the pipeline](docs/figures/summary_scan_level.png)

## Method

![Five scans unfolded: photo of the six faces (top) and fused anomaly map (bottom)](docs/figures/cases_unfolded.png)

1. **Crop.** The brick is found in every frame of the 640x480 wrist video by its colour (a colour model learnt per scan,
   then tracking) and cut as a tight 256 px square, background painted grey (`duplo_anomaly/brick_crop.py`).
2. **PatchCore per frame.** One model per colour (Anomalib 2.8.0, Wide ResNet-50-2, layers 2 + 3, greedy coreset of
   about 5,300 patch vectors), trained on one frame in 6 of the good scans of that colour. Output: the raw distance map
   of one frame in 2.
3. **Brick pose.** The camera's place comes from the arm's joint angles (URDF + hand-eye calibration); a brick model
   with its studs is fitted to the brick's outline in every frame, whatever way it lies (`duplo_anomaly/poses_any.py`).
4. **Map on the brick.** Every anomaly map is projected on the six faces of the brick, unfolded at 2 texels per mm
   (`duplo_anomaly/unfold6.py`).
5. **Fusion over time.** Per surface point, the 25th percentile over the views that saw it (5 or more): a point is
   anomalous only if it is high on more than 75 % of the frames. A mark on the plastic stays, a reflection moves and fades.
6. **Comparison with good bricks.** The fused map is divided by the brick's own median, compared with the mean map of
   good bricks of the same colour and pose (z-score), averaged over 3 x 3 texels; the score is the highest value.
   Defective if the score exceeds 5.93.

Details and ablations (memory size, backbones, crop size, number of views, threshold rules): [docs/EVALUATION.md](docs/EVALUATION.md).

## Wide ResNet-50-2 (deployed) or ResNet-18?

**All maps in this section are un-blurred**: no Gaussian on the per-frame maps (Anomalib's sigma = 4 is removed by
reading the exported graph just before it, `duplo_anomaly/noblur.py`), no 3 x 3 mean after fusion, drawn pixel by pixel
(no interpolation). The deployed chain and the published numbers above keep the blur; only these illustrations drop it.

<img src="docs/figures/nets.png" width="100%" alt="The six faces of a defective blue brick unfolded: texture, un-blurred ResNet-18 map, un-blurred Wide ResNet-50-2 map">

*The six faces of one brick unfolded (blue, resting studs up, dark marks on walls C and B; scan cap_20261206_072035).
(a) Texture. (b) ResNet-18 and (c) Wide ResNet-50-2: **un-blurred** fused anomaly map (25th percentile over the views,
divided by the brick's median, z-score against good blue bricks resting studs up; no Gaussian, no 3 x 3 mean, one
square per texel of 0.5 mm), one colour scale in sd of good bricks for both. Dashed lines on the colour bar = the
un-blurred thresholds, recomputed the same way for each backbone: mean + 4 sd of the 61 good scans' scores, 5.63
(Wide ResNet-50-2) and 5.71 (ResNet-18). Walls A to D and the top are all seen in 5 views or more in this turn (13 to
101), so nothing is relaxed. A brick resting studs up never shows its bottom face: **bottom face borrowed from a good
brick, for illustration** (same colour, resting studs down, scan cap_20261206_073254; its maxima 0.83 and 1.23), in
(a), (b) and (c). `scripts/noblur_maps.py`, `scripts/noblur_eval.py`, `scripts/make_nets.py`.*

On this brick the two backbones disagree on the verdict. Both put their hottest spot on the dark mark of wall C, but
Wide ResNet-50-2 reaches 9.36 there (1.66 times its threshold) and ResNet-18 only 5.65, just under its 5.71: ResNet-18
misses the brick. Above 4 sd, Wide ResNet-50-2 marks 174 mm² against 51 mm²; above the threshold, 71 mm² against
none. The thin diagonal mark on wall B reaches 5.89 against 3.47.

![Un-blurred per-frame anomaly maps of the two backbones on the same frames](docs/figures/backbones.png)

*Un-blurred per-frame PatchCore maps of the two feature extractors on the same crops: (a) model input, (b) Wide
ResNet-50-2, (c) ResNet-18. No Gaussian: each square is one 8 x 8 pixel patch of the 256 x 256 input, drawn without
interpolation. Each map is divided by its own median over the brick, so both backbones are on one scale (1 = typical
level of this brick in this frame; colour scale 1 to 1.6). Rows 1-2: blue brick with a black ring between the studs
(defective); rows 3-4: good blue brick, row 4 with glare on the studs; rows 5-6: the brick of the figure above
(defective, dark mark on wall C). Frames = the two where the Wide ResNet-50-2 map peaks highest.
`scripts/compare_backbones.py`.*

What the figures and the measurements show (all un-blurred):

- **In one frame, the contrast is similar.** Both maps peak on the defects (peak / median 1.54 and 1.48 for Wide
  ResNet-50-2, 1.61 and 1.51 for ResNet-18 on the ring; 1.63 and 1.59 against 1.56 and 1.46 on wall C). The median frame
  peak over all frames (one in 4) is 1.37 / 1.40 on the ring brick, 1.30 / 1.33 on the wall-C brick and 1.23 / 1.27
  on the good one: a single frame separates poorly with either backbone, which is why the chain fuses about 100 views.
  ResNet-18's map is more speckled on the good brick (row 4).
- **After fusion, Wide ResNet-50-2 separates better.** Whole chain on the 99 scans of the evaluation set, each backbone
  with its own un-blurred references and threshold (published models, so the good scans are in the PatchCore memory;
  references leave-one-out): Wide ResNet-50-2 detects 36 of 38 defective scans, ResNet-18 28 of 38, with no false
  alarm on the 61 good scans for either; AUROC 0.995 against 0.988. (The un-blurred fold-honest study, with memories
  retrained without the scan, gives 6.04 for the Wide ResNet-50-2 threshold.)
- **ResNet-18 is about 4 times faster and 7 times smaller.** On this laptop (OpenVINO CPU, 4 threads, x64 emulation on
  an ARM Windows laptop): 357-396 ms per frame against 90-93 ms; model files 132 MB against 19.5 MB; memory bank
  5,341 x 1,536 (31 MB) against 5,341 x 384 (8 MB) for the blue model.

The deployed models are Wide ResNet-50-2. ResNet-18 is published next to them as a lighter option; it would need its
own references and threshold.

## Dataset and models

- Dataset (CC BY 4.0, ~830 MB): https://huggingface.co/datasets/Camedpc/lego-duplo-anomaly-scans
  — 99 evaluated scans + 11 extra, wrist video 640x480 and 1080p video of each turn, joint angles, labels and defect
  descriptions in `metadata.csv`, and the operator's capture log (task ticks with times).
- Models (CC BY 4.0, ~580 MB): https://huggingface.co/Camedpc/lego-duplo-patchcore — the four deployed OpenVINO
  PatchCore models (Wide ResNet-50-2), the four ResNet-18 ones, and the good-brick reference with the threshold
  (`verdict_refs.npz`).

## Quick start

Python 3.10 or later.

```bash
git clone https://github.com/Camedpc/anomaly-detection-lego-duplo
cd anomaly-detection-lego-duplo
python -m venv .venv && . .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt "huggingface_hub[cli]"

# models (~500 MB) and the dataset (~800 MB; add --include "scans/cap_20261206_072323/*" for one scan only)
hf download Camedpc/lego-duplo-patchcore --local-dir models
hf download Camedpc/lego-duplo-anomaly-scans --repo-type dataset --local-dir data

# verdict on one scan (blue brick, black ring between the studs): about 3 min on a laptop CPU
python duplo_anomaly/verdict.py data/scans/cap_20261206_072323 --models models --refs models/verdict_refs.npz --out runs/cap_20261206_072323
# -> runs/<scan>/verdict.json ({"verdict": "defect", "score": 9.38, "hottest": {"face": "studs", ...}}) and verdict.png

# every scan, then the counts
python scripts/run_verdicts.py --data data --models models --refs models/verdict_refs.npz --out runs
python scripts/evaluate.py --runs runs --data data
python scripts/evaluate.py --published     # the 5-fold table above, from the stored scores

pytest                                      # fast tests; the end-to-end one needs DUPLO_DATA=data DUPLO_MODELS=models
```

Retrain the memories (needs `pip install -r requirements-train.txt`: anomalib 2.8.0, torch, timm; CPU is enough):

```bash
python scripts/train_patchcore.py --data data --out my_models                    # one model per colour, all good scans
python scripts/train_patchcore.py --data data --out fold0_models --not-fold 0    # without the good scans of fold 0
# fused maps of the good scans, then the reference and threshold (mean + 4 sd)
python scripts/run_verdicts.py --data data --models my_models --label good --out runs_good
python scripts/build_reference.py --runs runs_good --data data --out my_refs.npz
```

The 5-fold evaluation repeats this per fold: models and reference without fold f, then good scans of fold f and every
defective scan scored with them (`run_verdicts.py --fold f`). The published table used a reference that is also
symmetrised over the brick's symmetries (research code, not included); `build_reference.py` implements the recipe of the
shipped `verdict_refs.npz`, so expect small differences.

## Repository structure

```text
duplo_anomaly/            the inspection chain
  verdict.py              one scan -> verdict.json, verdict.png (steps 1-6 above)
  brick_crop.py           find and crop the brick (same crop as in training)
  poses_any.py            brick pose in every frame, whatever way it lies
  unfold6.py              the six faces unfolded; projection of the maps
  geometry.py             camera pose from the joint angles (URDF + hand-eye)
  brick_colour.py         brick colour from the pictures
  inspect360/             brick and camera models
  arm/                    SO-101 URDF and hand-eye calibration
  verdict_refs.npz        good-brick reference and threshold (same as on the model hub)
  noblur.py               un-blurred per-frame maps (the exported graph read before its Gaussian), for figures
scripts/
  train_patchcore.py      build the PatchCore memories from the dataset and export them to OpenVINO
  run_verdicts.py         run the chain on many scans
  build_reference.py      good-brick reference and threshold from good scans
  evaluate.py             detection / false-alarm counts
  noblur_maps.py          un-blurred fused maps of many scans, both backbones
  noblur_eval.py          their references, thresholds, scores and backbone disagreements
  compare_backbones.py    un-blurred per-frame maps and speed of the two backbones
  make_nets.py            the six faces unfolded: texture and un-blurred fused map of each backbone
  readme_video.sh         small copy of the presentation video for the README (under 10 MB)
results/                  per-scan scores of the 5-fold evaluation, the per-fold thresholds, and the un-blurred scores of both backbones
docs/                     evaluation notes and figures
tests/                    smoke tests
```

## Limitations

- One recording campaign: one table, one camera, one light, 110 scans. No separate test day.
- The method was tuned on the same scans it is evaluated on (fold-honest for the memories, references and thresholds,
  not for the design choices).
- A brick that is anomalous everywhere (wrong colour, uniformly dirty) is not detected: the map is divided by the
  brick's own median. A defect covering more than about half of the visible surface is missed for the same reason.
- Only 2x2 bricks of four colours in three poses; a new colour or shape needs good scans of it.
- Labels are per scan; there are no pixel masks, so there is no pixel-level metric.
- Scoring a scan takes about 3 min on a laptop CPU (x64 emulation; pose fitting ~80 s, PatchCore ~60 s for 100 frames).

## Acknowledgements

Intel Physical AI Hackathon (Zurich, 2026) and Intel for the hardware and Physical AI Studio; the Robot'X team of École
polytechnique; [Anomalib](https://github.com/open-edge-platform/anomalib) and
[OpenVINO](https://github.com/openvinotoolkit/openvino); PatchCore (Roth et al., *Towards Total Recall in Industrial
Anomaly Detection*, CVPR 2022); the SO-101 arm by TheRobotStudio and Hugging Face (the URDF in `duplo_anomaly/arm/`
comes from it).

## Licence

Code: MIT ([LICENSE](LICENSE)). Data and models: CC BY 4.0.

## Citation

```bibtex
@misc{robotx2026duplo,
  title  = {Anomaly detection on LEGO DUPLO bricks with PatchCore and temporal fusion on the brick surface},
  author = {{Team Robot'X, {\'E}cole polytechnique}},
  year   = {2026},
  note   = {Intel Physical AI Hackathon, Zurich},
  howpublished = {\url{https://github.com/Camedpc/anomaly-detection-lego-duplo}}
}
```
