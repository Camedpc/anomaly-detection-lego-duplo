# Evaluation notes

Summary of the experiments behind the README numbers. The experiments themselves were run with research scripts on a
CPU cluster; only the final chain and the per-scan scores (`results/`) are in this repository.

## Protocol

- 99 scans = 61 good + 38 defective, 4 colours x 3 resting poses. 5 folds: a good scan's fold is its rank in time order
  within colour x pose, modulo 5. A defective scan is scored by the 5 fold models: 190 "defect items", 38 independent scans.
- Fold-honest: for fold f the PatchCore memories, the good-brick reference and the threshold never contain the good scans
  of fold f. Threshold of fold f = mean + 4 sd of the scores of the good scans of the other folds, each scored with a
  reference that also leaves out its own fold.
- Unit of analysis = the scan. Confidence intervals: bootstrap over scans, or Clopper-Pearson for proportions.
- No pixel masks exist (labels are per scan), so there is no pixel AUROC / AU-PRO.

## Stages of the pipeline (scan level)

| stage | pooled AUROC [95 % CI] | misses /190 (scans) at the fold-honest threshold | false alarms /61 |
|---|---|---|---|
| frames, raw PatchCore peak, mean of the top 10 % frames | 0.954 [0.911, 0.985] | 127 (27) | 0 |
| frames, ratio score (peak / mean in the brick), top 10 % | 0.996 [0.985, 1.000] | 38 (10) | 0 |
| fusion on the faces (25th percentile over views), raw | 0.991 [0.974, 1.000] | 118 (27) | 0 |
| fusion, divided by the brick's median, 3x3 | 0.999 [0.998, 1.000] | 21 (7) | 0 |
| **fusion + good-brick reference (final rule)** | 0.995 [0.982, 1.000] | **6 (2)** | **0** |

In ranking terms (AUROC) the self-normalised fusion is as good as the final rule; what the good-brick reference buys is
margin at a fixed threshold that needs no label: misses 38 -> 21 -> 6 while false alarms stay at 0.

![Threshold study](figures/threshold_study.png)

## Threshold

Good scans (fold-honest): mean 3.04, sd 0.72, max 4.82. Fixed-threshold sweep: false alarms reach 0 at 4.83, misses stay
at 6/190 up to 6.78, so there is a plateau 4.8-6.8 with identical errors; 5.93 sits in the middle. k in mean + k sd:
0 false alarm from k = 3.25, fewest errors for k in [3.25, 4.5]. Re-estimating the threshold from n random good scans:
about 16-24 good scans make it stable. Shapiro-Wilk on the 61 good scores: W = 0.972, p = 0.17.

![Score of each defective scan relative to the threshold](figures/defect_margins.png)

## Fusion rule

| percentile over the views of a point | raw | self-normalised, 3x3 | + good-brick reference |
|---|---|---|---|
| 10th | 177 / 135 / 0 | 190 / 26 / 0 | 189 / 8 / 0 |
| **25th** | 182 / 118 / 0 | 190 / 21 / 0 | **189 / 6 / 0** |
| 50th | 182 / 104 / 0 | 189 / 15 / 0 | 186 / 6 / 0 |
| 75th | 180 / 108 / 0 | 189 / 20 / 0 | 187 / 8 / 0 |

Cells: defect items above every held-out good of their colour /190, misses /190 and false alarms /61 at the
fold-honest threshold. The percentile hardly matters; the normalisations do.

## Number of views

About 25 views (one frame in 8 of the 7 s turn) give the full result (6 misses); below 13 views the outcome depends on
which frames are picked; coverage of the six faces is about 78 %.

## Per-frame model, end to end (5 folds, after fusion + reference)

| per-frame model | misses /190 (scans) | false alarms /61 |
|---|---|---|
| **one memory per colour, WRN-50-2, bank 6000, 256 px crop (published)** | 6 (2) | 0 |
| same, coreset seeds 1 and 2 | 6 (2), 6 (2) | 0, 0 |
| per colour, bank 1500 | 9 (3) | 0 |
| per colour, 384 px crop | 4 (1) | 0 |
| one memory for the four colours | 11 (3) | 0 |
| common memory, ResNet-18 | 21 (8) | 0 |
| common memory, PaDiM | 176 | 1 |
| 1 / 2 / 3 good scans per colour x pose in the memory | 19 (7) / 12 (4) / 13 (3) | 0 |
| colour never in the memory (chroma-normalised) | 4 (2) | 0 |

![End-to-end variants](figures/e2e_variants.png)

Frame-level ablations (no fusion): the coreset curve flattens from about 4000 patches; greedy coreset at 500 patches beats
random subsampling at 6000; layers 2 + 3 are best; ResNet-50, ResNet-101 and WRN-101-2 do not beat WRN-50-2; the number of
good scans matters much more than the number of frames per scan.

Latency (Intel i7-14700K, torch CPU, one frame): WRN-50-2 bank 6000 at 256 px, 333 ms on 1 thread, 110 ms on 8 threads.

## A brick anomalous everywhere

The final rule only sees a place hotter than the rest of the same brick. On real fused maps with a synthetic hot region,
detection is 100 % up to 48 % of the seen surface and drops to about 10 % above 52 %; a uniform change is never detected.
A good brick scored with the memory of another colour is judged good (183 / 183). None of the 99 scans shows this (the
largest real defect covers 16 % of the surface). A safeguard (also testing the raw level of the fused map against good
bricks) catches these cases with 0 / 61 false alarms on the evaluation scans, but trips on blur or exposure changes; it is
not in the published chain.

## What is tuned on the evaluation data

Chosen after looking at these 99 scans: the score definition, the 25th percentile, the normalisations of the fusion and
k = 4. Not available: pixel masks, a second object, a separate test day (except the 10 good scans recorded before the
main session, all judged good).
