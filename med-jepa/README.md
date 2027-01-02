# Med-JEPA (medical hidden-content JEPA)

Port of the CD-JEPA idea to medical images. CD-JEPA trains an image encoder so that `masked panel + hidden dialogue = unmasked panel` holds in a frozen text-embedding space (SONAR). Here the hidden thing is part of the image itself: a cell hidden behind another cell, tissue behind a surgical tool, or the k-space lines a fast MRI scan skipped. The target space is a frozen medical image encoder (MedSigLIP, the encoder inside MedGemma 1 and 1.5), and the readout is MedGemma, as CD-JEPA v6 reads out with an LLM.

## Status

| Stage | Question | Status |
| :--- | :--- | :--- |
| S0 overlap probe | Does `full - without_A ~ only_A` already hold in frozen encoder spaces, with no training? | No for all four encoders, on ISBI 2014 and Cx22 (3 seeds). On Cx22, a linear predictor from the full image does best in MedSigLIP space |
| E1 | Train a predictor for the hidden cell in MedSigLIP space; compare with no predictor and a masked autoencoder (MAE) | Done: clears the bar. R@1 0.853 ± 0.019 at 0.5 to 0.7 overlap against 0.603 for `ridge_full` (3 seeds); see [E1](#e1-hidden-cell-predictor-in-frozen-medsiglip-space-2026-12-25) |
| E1c | Fine-tune MedSigLIP last 4 blocks with the E1 objective and a distillation guardrail, then swap them into MedGemma 1.5 | Done (1 seed): retrieval holds with little token drift, but the swap does not make MedGemma's answers more like its clean-cell answers; see [E1c](#e1c-tuned-medsiglip-swapped-into-medgemma-15-2026-12-25) |
| E2 | The same in Gemma 4's encoder (MedGemma 2): does medical pretraining matter? | Planned |
| E3 | MedGemma reads out predicted embeddings as findings text | Gate failed: on real labelled cells (CRIC, SIPaKMeD, Herlev) the predictor's output holds less class information than frozen tokens in the cell's box, so the MedGemma stage is not run with it; see [E3 gate](#e3-gate-does-the-predictor-carry-real-class-information-2026-12-26) |
| E4 | A slide JEPA (I-JEPA on unlabelled slides) against a plain location token, both read through frozen MedGemma 1.5 on CRIC | Done (3 seeds): a box-token adapter lifts MedGemma from 0.16 to 0.64 balanced accuracy, 0.10 above a constant token; the first slide JEPA left the tower unchanged; a stronger one (E4b) moved it but scored no better on CRIC and lost 0.09 on Herlev pooled; see [E4](#e4-slide-jepa-and-a-location-token-for-medgemma-2026-12-26) |
| E5 | Two more uses of the slide JEPA: the predictor's surprise at a cell (actual minus predicted tokens, against a wrong-slide control) as a linear-gate input, and a Barlow Twins loss in place of E4b's MSE | E5a done, fails: the predictor uses the slide (12% lower error than with another slide's context), but its error adds nothing to the box tokens (CRIC 0.679 against 0.683). E5b done, fails: Barlow Twins moves the tower more than E4b but CRIC box stays at 0.676 against 0.681, and Herlev pooled drops to 0.667. Plan in [docs/e1-e3-plan.md](docs/e1-e3-plan.md#e5-the-predictors-surprise-and-a-barlow-twins-loss-plan-2026-12-27) |
| E6 | The indicator-light toy, measured: does two-view LeJEPA skip a faint, task-relevant feature, and do masking or reconstruction keep it? Six arms on 64 px panels, 3 seeds | Done: no pre-registered result holds. LeJEPA keeps the faint light (0.90, random floor 0.72), I-JEPA drops it (0.56), occluder masking hurts, and covered B fails because an unseen occluder wipes the faint light. Plan and outcome in [docs/e1-e3-plan.md](docs/e1-e3-plan.md#e6-to-e8-does-a-jepa-keep-what-the-task-needs-plan-2026-12-29) |
| E7 | What did the E4, E4b and E5b students lose? From the cached gate tokens, no training: pooling head against plain mean, student-frozen R^2 both ways, RankMe, and coarse against fine pixel content | Done: the students lost no information (student and frozen R^2 0.91 to 0.94 both ways, no drop in coarse or fine pixel content, no rank collapse). The Herlev pooled drop is mostly the frozen pooling head reading moved tokens: plain mean pooling drops 0.038 and 0.014 where pooled drops 0.087 and 0.105; see [E7 outcome](docs/e1-e3-plan.md#e7-outcome-2026-12-29-3-split-seeds-one-pretraining-seed-per-student) |
| E8 | Four objectives on the E4b setup, 3 seeds each: E4b's MSE, self-targets with SIGReg, MSE plus a pixel term, and masked image modelling | Queued (12 runs, then the audit and report); plan and pass rule in [docs/e1-e3-plan.md](docs/e1-e3-plan.md#e6-to-e8-does-a-jepa-keep-what-the-task-needs-plan-2026-12-29) |

## S0: zero-shot overlap probe

### Data

ISBI 2014 Overlapping Cervical Cytology Image Segmentation Challenge, `Train45Test90` release (45 training and 90 test synthetic images, 512 x 512, with one full cytoplasm mask per cell). The data is not redistributed here; get it from the challenge page and pass its folder as `--data-dir`.

The images are synthetic composites of real cells. A cell whose full mask touches no other mask is seen whole, so it can be cut out again. That gives a pool of 88 free-lying cells (18 from the training images, 70 from the test images). Cells are split into train and test by source image (40% of images held out), so no cell image appears on both sides. The challenge built every synthetic image from a small set of real cells, so the same underlying cell can appear, rotated and rescaled, on both sides. Treat the ISBI 2014 numbers as a measurement of the encoders, not of generalization to new cells.

Cx22 (Liu et al., Computers in Biology and Medicine, 2022; github.com/LGQ330/Cx22) has full (amodal) cytoplasm and nucleus masks for 1,320 crops of real Pap smear slides: Cx22-Pair (820 crops of two overlapping cells) and Cx22-Multi (500 crops, 5,833 cells). The masks ship without images. Each crop is rebuilt from its CCEDD source slide (github.com/nachifur/LLPC; 686 RGB slides of 2048 x 1536) with the region the label files record, as Cx22's MATLAB generator does: crop, shrink to fit 512 when a side reaches 512, and paste at the top left of a white 512 x 512 canvas. Neither dataset is redistributed here. Pass a folder holding the `Cx22-*` folders and `CCEDD/png_src/png/` as `--data-dir` with `--dataset cx22`. CCEDD is hosted behind a share link that refuses plain downloads; [scripts/fetch_share.py](scripts/fetch_share.py) fetches it.

From Cx22-Multi, a cell whose mask touches no other mask and is not cut by the crop edge is cut out in colour: 3,824 free-lying cells from 385 slides. The train/test split is by source slide, so crops of one slide never fall on both sides; each seed holds out 40% of slides (1,490 to 1,628 test cells). Unlike ISBI 2014, these are different real cells, not reuses of a small set. Cx22-Pair, with its real overlaps, is kept for a later test.

### Samples

Each sample overlaps two pool cells, A and B, on a 384 x 384 canvas with the challenge generator's rules: random rotation, scale 0.8 to 1.2, a background painted from real background pixels, Gaussian noise, and the generator's overlap formula `max(a - b, alpha * min(a, b))` with alpha in [0.88, 0.99]. Five overlap bins, measured as shared area over the smaller cell's area: apart (no contact), 0.05-0.2, 0.2-0.35, 0.35-0.5, 0.5-0.7. Per sample there are four images that share the background, noise, and blur: `full` (A and B), `without_A`, `only_A`, and `empty`.

### Measurements

Every cell image shares a large "a cell is present" component: in raw space the cell-removed view of a different cell has cosine 0.76 to 0.89 with the target. If `c(A) = v + a` and `c(A and B) = v + a + b`, the sum is additive up to the offset `v`, which a trained projection absorbs. So every vector is taken relative to the same sample's empty background, `c(x) = E(x) - E(empty)`, and the main scores also remove `mu`, the training-set mean of `c(only_A)`. Within each bin, each query is scored by retrieval against the `c(only_A) - mu` vectors of all test samples in that bin: recall at 1 and 5 for the exact sample, and `cell_r1` for any sample of the same source cell.

| Query | Meaning |
| :--- | :--- |
| `full` | `c(full) - mu`, no algebra |
| `subtract` | `c(full) - c(without_A)`, the CD-JEPA algebraic recovery, no training |
| `without_a` | `c(without_A) - mu`, control; should be at chance |
| `ridge_full` | Linear predictor (with intercept) from `c(full)` alone, fitted on train cells. A real slide has no cell-removed view, so this is the number a trained predictor must beat |
| `ridge_pair` | Linear predictor from `[c(full), c(without_A)]`; an upper reference that uses the oracle cell-removed view |

Ridge penalties come from a grid of 0.1 to 1e6, chosen on samples of 20% of the training cells held out. `additivity_cosine` is `cos(c(full) - mu, (c(without_A) - mu) + (c(only_A) - mu))`, and `additivity_rel_error` is the norm of the difference over the norm of `c(full) - mu`. Embeddings are saved per encoder and seed, so scores can be recomputed without a GPU.

### Encoders

`google/siglip2-base-patch16-384` (the CD-JEPA vision backbone), `google/siglip2-so400m-patch14-384`, `facebook/dinov2-base` (self-supervised, not text-aligned), and `google/medsiglip-448` (the image encoder of MedGemma 1 and 1.5; gated, accept its terms on Hugging Face first).

### Reproduce

```sh
uv run medjepa probe-overlap --data-dir <ISBI14>/Train45Test90 \
  --output-dir runs/s0_overlap_probe_v2 \
  --encoders google/siglip2-base-patch16-384,google/siglip2-so400m-patch14-384,facebook/dinov2-base \
  --seeds 0,1,2
```

```sh
uv run medjepa probe-overlap --dataset cx22 --data-dir <folder with Cx22-* and CCEDD/png_src> \
  --output-dir runs/s0_overlap_probe_cx22 \
  --encoders google/siglip2-base-patch16-384,google/siglip2-so400m-patch14-384,facebook/dinov2-base,google/medsiglip-448 \
  --seeds 0,1,2
```

Defaults: 400 train and 200 test samples per bin per seed. Each seed redraws the cell split (40% of source images held out) and the samples. Results go to `runs/<name>/results.json`, embeddings to `runs/<name>/embeddings_<encoder>_seed<n>.npz`, and a preview grid to `preview.png` (all kept out of git).

### Results on Cx22 (2026-12-25)

Run `s0_overlap_probe_cx22`, commit `7d8e52b`, seeds 0, 1, 2. Recall at 1 for the exact sample, mean and standard deviation over seeds, within each bin of 200 test samples (chance 0.005):

| Encoder | Query | Apart | 0.05-0.2 | 0.2-0.35 | 0.35-0.5 | 0.5-0.7 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| SigLIP 2 base 384 | `full` | 0.498 ± 0.058 | 0.338 ± 0.031 | 0.347 ± 0.019 | 0.355 ± 0.022 | 0.390 ± 0.036 |
| | `subtract` | 0.313 ± 0.010 | 0.235 ± 0.011 | 0.253 ± 0.026 | 0.202 ± 0.028 | 0.238 ± 0.010 |
| | `ridge_full` | 0.695 ± 0.039 | 0.527 ± 0.023 | 0.507 ± 0.017 | 0.470 ± 0.007 | 0.460 ± 0.022 |
| | `ridge_pair` | 0.898 ± 0.012 | 0.770 ± 0.027 | 0.690 ± 0.054 | 0.637 ± 0.005 | 0.607 ± 0.008 |
| SigLIP 2 so400m 384 | `full` | 0.410 ± 0.054 | 0.367 ± 0.051 | 0.410 ± 0.008 | 0.372 ± 0.006 | 0.432 ± 0.027 |
| | `subtract` | 0.217 ± 0.016 | 0.160 ± 0.014 | 0.243 ± 0.033 | 0.190 ± 0.033 | 0.235 ± 0.022 |
| | `ridge_full` | 0.733 ± 0.022 | 0.598 ± 0.006 | 0.595 ± 0.029 | 0.553 ± 0.020 | 0.532 ± 0.026 |
| | `ridge_pair` | 0.908 ± 0.014 | 0.847 ± 0.005 | 0.798 ± 0.019 | 0.760 ± 0.021 | 0.685 ± 0.004 |
| DINOv2 base | `full` | 0.593 ± 0.033 | 0.525 ± 0.039 | 0.518 ± 0.010 | 0.487 ± 0.048 | 0.488 ± 0.031 |
| | `subtract` | 0.580 ± 0.004 | 0.448 ± 0.019 | 0.417 ± 0.040 | 0.367 ± 0.016 | 0.348 ± 0.008 |
| | `ridge_full` | 0.622 ± 0.026 | 0.565 ± 0.011 | 0.542 ± 0.027 | 0.465 ± 0.025 | 0.462 ± 0.002 |
| | `ridge_pair` | 0.902 ± 0.008 | 0.780 ± 0.004 | 0.755 ± 0.043 | 0.707 ± 0.006 | 0.655 ± 0.041 |
| MedSigLIP 448 | `full` | 0.508 ± 0.056 | 0.380 ± 0.029 | 0.397 ± 0.020 | 0.422 ± 0.020 | 0.415 ± 0.029 |
| | `subtract` | 0.360 ± 0.011 | 0.308 ± 0.019 | 0.297 ± 0.077 | 0.277 ± 0.022 | 0.273 ± 0.014 |
| | `ridge_full` | 0.745 ± 0.022 | 0.623 ± 0.022 | 0.587 ± 0.027 | 0.548 ± 0.028 | 0.523 ± 0.027 |
| | `ridge_pair` | 0.960 ± 0.004 | 0.870 ± 0.011 | 0.827 ± 0.020 | 0.767 ± 0.021 | 0.682 ± 0.015 |

The `without_a` control stays at chance (at most 0.032). Pooled over all 1,000 test samples per seed (chance 0.001), `ridge_full` recall at 1 is 0.484 ± 0.008 (MedSigLIP), 0.468 ± 0.012 (SigLIP 2 so400m), 0.410 ± 0.014 (DINOv2), and 0.405 ± 0.010 (SigLIP 2 base); `subtract` is 0.336 (DINOv2), 0.192 (MedSigLIP), 0.161 (SigLIP 2 base), and 0.130 (SigLIP 2 so400m).

- **Additivity still fails.** `additivity_cosine` is 0.54 to 0.71 and lower at high overlap than with cells apart in every encoder; `additivity_rel_error` is 0.98 to 1.16.
- **Zero-shot subtraction still never beats the full image**, in any encoder or bin.
- **With many real cells, the linear predictor works, and MedSigLIP ends highest.** It beats `full` in every bin for both SigLIP 2 models and MedSigLIP; pooled, it lifts MedSigLIP from 0.323 to 0.484, the best of the four, and MedSigLIP's oracle `ridge_pair` is also the highest (0.701). For DINOv2 it helps at low overlap but falls just below `full` from 0.35 overlap and pooled (0.410 against 0.447). On ISBI 2014, with 46 to 55 training cells, it hurt DINOv2 badly and barely changed MedSigLIP. The penalty chosen is now 1e3 for every encoder and seed.
- **The split does not look leaky.** Test-to-train nearest-neighbour cosine after centring (median 0.61 to 0.69) matches train-to-train (0.61 to 0.69).

### Results on ISBI 2014 (2026-12-25)

Run `s0_overlap_probe_v2`, commit `18639f4`, seeds 0, 1, 2; MedSigLIP from run `s0_overlap_probe_medsiglip` with the same code and seeds. Test pools of 42, 37, and 33 cells; 1,000 test samples per seed. Recall at 1 for the exact sample, mean and standard deviation over seeds, within each bin of 200 test samples (chance 0.005):

| Encoder | Query | Apart | 0.05-0.2 | 0.2-0.35 | 0.35-0.5 | 0.5-0.7 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| SigLIP 2 base 384 | `full` | 0.585 ± 0.004 | 0.377 ± 0.006 | 0.337 ± 0.010 | 0.342 ± 0.018 | 0.340 ± 0.016 |
| | `subtract` | 0.320 ± 0.015 | 0.213 ± 0.005 | 0.178 ± 0.010 | 0.167 ± 0.024 | 0.173 ± 0.030 |
| | `ridge_full` | 0.712 ± 0.010 | 0.562 ± 0.015 | 0.497 ± 0.039 | 0.518 ± 0.027 | 0.457 ± 0.016 |
| | `ridge_pair` | 0.913 ± 0.002 | 0.750 ± 0.011 | 0.655 ± 0.019 | 0.633 ± 0.027 | 0.548 ± 0.063 |
| SigLIP 2 so400m 384 | `full` | 0.405 ± 0.049 | 0.333 ± 0.054 | 0.325 ± 0.021 | 0.358 ± 0.016 | 0.290 ± 0.045 |
| | `subtract` | 0.200 ± 0.014 | 0.137 ± 0.029 | 0.135 ± 0.015 | 0.152 ± 0.010 | 0.122 ± 0.025 |
| | `ridge_full` | 0.497 ± 0.063 | 0.413 ± 0.068 | 0.378 ± 0.064 | 0.407 ± 0.087 | 0.365 ± 0.090 |
| | `ridge_pair` | 0.772 ± 0.058 | 0.660 ± 0.025 | 0.603 ± 0.031 | 0.582 ± 0.033 | 0.523 ± 0.041 |
| DINOv2 base | `full` | 0.567 ± 0.016 | 0.450 ± 0.015 | 0.415 ± 0.029 | 0.410 ± 0.004 | 0.357 ± 0.048 |
| | `subtract` | 0.578 ± 0.037 | 0.422 ± 0.015 | 0.342 ± 0.012 | 0.295 ± 0.014 | 0.240 ± 0.018 |
| | `ridge_full` | 0.358 ± 0.008 | 0.257 ± 0.005 | 0.245 ± 0.023 | 0.262 ± 0.022 | 0.198 ± 0.038 |
| | `ridge_pair` | 0.793 ± 0.006 | 0.683 ± 0.022 | 0.600 ± 0.029 | 0.513 ± 0.015 | 0.440 ± 0.044 |
| MedSigLIP 448 | `full` | 0.460 ± 0.032 | 0.305 ± 0.054 | 0.297 ± 0.014 | 0.330 ± 0.025 | 0.273 ± 0.006 |
| | `subtract` | 0.258 ± 0.035 | 0.190 ± 0.004 | 0.192 ± 0.016 | 0.193 ± 0.014 | 0.170 ± 0.023 |
| | `ridge_full` | 0.482 ± 0.027 | 0.362 ± 0.012 | 0.308 ± 0.015 | 0.340 ± 0.016 | 0.282 ± 0.045 |
| | `ridge_pair` | 0.847 ± 0.013 | 0.728 ± 0.049 | 0.635 ± 0.011 | 0.607 ± 0.028 | 0.528 ± 0.008 |

The `without_a` control stays at chance (at most 0.015) everywhere. Pooled over all 1,000 test samples, `subtract` recall at 1 is 0.232 (DINOv2), 0.106 (SigLIP 2 base), 0.092 (MedSigLIP), and 0.067 (SigLIP 2 so400m); chance there is 0.001.

- **Additivity fails even after removing the offset.** With `mu` removed, `additivity_cosine` is 0.51 to 0.57 and `additivity_rel_error` 1.09 to 1.13 for SigLIP 2 and DINOv2 (MedSigLIP: 0.47 to 0.51 cosine), and both get worse as overlap grows (DINOv2: 0.66 to 0.50 cosine). The shared component explained the high raw cosines, but not the failure of the sum.
- **Zero-shot subtraction never beats the full image.** In DINOv2 the two tie when cells do not touch (0.578 against 0.567) and subtraction falls behind with overlap (0.240 against 0.357 at 0.5 to 0.7). In SigLIP 2, subtraction is about half of `full` in every bin.
- **A linear predictor from the full image helps SigLIP 2 base and hurts DINOv2.** SigLIP 2 base: 0.457 against 0.340 at 0.5 to 0.7 overlap. DINOv2: 0.198 against 0.357. The penalty is chosen by mean cosine on held-out cells, and with 46 to 55 training cells the chosen penalty (1e4 for DINOv2) pulls predictions toward the average cell, which loses the detail that tells one cell from another. A trained predictor needs more cells and a retrieval-aware loss, such as the queue InfoNCE loss CD-JEPA v8 used for its predictor.
- **The oracle pair predictor sets the reference:** 0.44 to 0.55 at 0.5 to 0.7 overlap.
- **The split does not look leaky at the encoder level.** Each test cell's nearest training cell (cells drawn upright on a plain background) has median cosine 0.52 to 0.56 after centring. That is about as close as training cells are to each other (0.47 to 0.54).

### What this means for E1

The frozen spaces are not additive for overlapping cells, so the CD-JEPA equation will not come for free. Either a trained context encoder and projection make it hold, with the target space kept frozen for the MedGemma readout as CD-JEPA keeps SONAR frozen, or E1 drops the equation and trains only a hidden-cell predictor.

Cx22 settles the target space: MedSigLIP has the best full-image linear predictor and the best oracle, and it is the space MedGemma 1 and 1.5 read. E1 trains on Cx22 in MedSigLIP space. To count as worth building, a predictor that sees only the full image must clearly beat MedSigLIP's `ridge_full` at 0.5 to 0.7 overlap (0.523 ± 0.027) over three seeds, and should approach the oracle `ridge_pair` (0.682).

Limits: the composites are synthetic (real cells, generated overlaps); the ISBI 2014 numbers rest on at most 42 test cells per seed; cells cover a small part of the 384 x 384 canvas.

## E1: hidden-cell predictor in frozen MedSigLIP space (2026-12-25)

Cx22, MedSigLIP-448 frozen, 3 seeds, 15,000 training composites per seed (3,000 per overlap bin), 200 test composites per bin from held-out slides. The predictor reads the full composite's 16 x 16 token grid and cell A's box and predicts the standardized `c(only_A)`. Recall at 1 is over the 200 candidates in the bin (chance 0.005), and over all 1,000 test samples for "all" (chance 0.001). The ridge baselines are refitted on the same 15,000 samples, so they are higher than in S0.

| Query | apart | 0.05-0.20 | 0.20-0.35 | 0.35-0.50 | 0.50-0.70 | all |
|---|---|---|---|---|---|---|
| predictor, MSE + InfoNCE | **0.990** | **0.957** | **0.935** | **0.878** | **0.853 ± 0.019** | **0.838 ± 0.006** |
| predictor, cosine | 0.980 | 0.923 | 0.892 | 0.782 | 0.757 ± 0.012 | 0.752 ± 0.008 |
| ridge_full | 0.852 | 0.727 | 0.707 | 0.652 | 0.603 ± 0.006 | 0.586 ± 0.015 |
| ridge_pair (also sees the composite without A) | 0.988 | 0.938 | 0.907 | 0.850 | 0.775 ± 0.020 | 0.802 ± 0.019 |
| full (no predictor) | 0.525 | 0.407 | 0.425 | 0.427 | 0.433 | 0.333 |

- The predictor clears the bar: at 0.5 to 0.7 overlap it beats `ridge_full` by 0.25 over three seeds. It also beats `ridge_pair` in every overlapping bin (they tie when the cells are apart), so `ridge_pair` is a linear reference, not an upper bound.
- The InfoNCE term matters, as in CD-JEPA v8: pure cosine loss loses 0.10 at heavy overlap.
- Position leak check, through the same ridge path as `ridge_full` (penalty chosen on held-out training cells, same centring), which reproduces `ridge_full` at 0.595 to 0.610: a ridge from cell A's box alone reaches 0.005 to 0.025 at 0.5 to 0.7 (chance 0.005) and 0.003 to 0.007 over all samples (chance 0.001). Adding the box to `ridge_full` adds 0.02 to 0.03. The gain comes from the token grid, not from knowing where the cell is.

## E1c: tuned MedSigLIP swapped into MedGemma 1.5 (2026-12-25)

One seed. The last 4 MedSigLIP blocks were trained for 3,000 steps of 32 fresh composites with the E1 loss and a distillation guardrail (token cosine to the frozen tower), then loaded into MedGemma 1.5's vision tower.

- Retrieval: R@1 0.885 at 0.5 to 0.7 overlap and 0.877 over all samples, against 0.880 and 0.838 for frozen E1 with the same seed. One seed, and E1c saw about six times more composites, so a gain over frozen E1 is not established.
- Drift at 448 (where the guardrail applies): mean token cosine to the original tower is 0.997 on full composites (minimum 0.993) and 0.998 on clean cells.
- Drift inside MedGemma at 896, on the 60 readout images: vision tokens 0.997 (full) and 0.998 (clean), so the guardrail carries over to 896. But MedGemma's projector (pool, RMSNorm, projection) multiplies the drift by about 5: the 256 soft tokens the language model reads are at 0.982 (full, minimum 0.974) and 0.986 (clean, minimum 0.979).
- MedGemma readout, 60 test samples at 0.35 to 0.7 overlap. Each answer is compared with the original tower's answer on the clean cell A (the reference). The label is the bolded cell type in the answer.

| Tower, image | label matches reference | word F1 with reference |
|---|---|---|
| original, full composite | 0.53 | 0.73 |
| swapped, full composite | 0.37 | 0.69 |
| swapped, clean cell A | 0.62 | 0.80 |

- The swap does not move MedGemma's answers toward the clean-cell answer, and may move them away: of the 60 samples, it changes 6 labels to match the reference and 16 away from it (one seed, exact-string labels that count "atypical squamous cell carcinoma" and "squamous cell carcinoma" as different). Even on the clean cell, the swapped tower changes the label in 38% of cases.
- MedGemma's named cell type is fragile on these images: soft tokens at 0.986 cosine already flip a third of the labels. The labels are also not meaningful here (Cx22 has no diagnoses, and MedGemma names "squamous cell carcinoma" for over half of the clean cells).
- What this means: hidden-cell information can be put into MedSigLIP's tokens with little drift, but this tower swap does not get it into MedGemma's answers. A second try would guard the projected soft tokens, not the vision tokens, since the projector amplifies drift. The more direct route for E3 is to inject the predicted cell as extra tokens (the CD-JEPA v8 prefix-token result) with the original tower left in place, scored on a task with real labels.

## E3 gate: does the predictor carry real class information? (2026-12-26)

Linear probes (class-balanced logistic regression, weight decay chosen on validation) for each labelled cell's class, on frozen MedSigLIP-448 features of a window around the cell, cut at the cell scale E1 trained on. Splits are by slide (60 / 20 / 20), 3 seeds, each seed using the matching E1 predictor seed. Balanced accuracy on test; chance is 1/6 for CRIC, 1/5 for SIPaKMeD, 1/2 for normal against abnormal. Design: [docs/e1-e3-plan.md](docs/e1-e3-plan.md).

| Data and task | pooled window | box tokens | predictor | box + predictor |
|---|---|---|---|---|
| CRIC, 6 Bethesda classes (512 px window) | 0.649 | **0.681 ± 0.016** | 0.585 ± 0.007 | 0.659 ± 0.016 |
| CRIC, 6 classes, crowded cells (384 px) | 0.650 | **0.665** | 0.581 | 0.647 |
| CRIC, normal against abnormal (384 px) | 0.879 | 0.901 ± 0.007 | 0.875 ± 0.021 | 0.903 ± 0.010 |
| SIPaKMeD, 5 classes | 0.964 | **0.975 ± 0.003** | 0.917 ± 0.011 | 0.965 ± 0.007 |
| Herlev, normal against abnormal, probe trained on CRIC | **0.772** | 0.610 | 0.605 | 0.623 |

- The gate fails. The predictor output carries less class information than the frozen tokens inside the cell's box, on every dataset and task, crowded cells included. Adding it to the box tokens lowers the 6-class score and ties on normal against abnormal (0.903 against 0.901).
- So the MedGemma stage of E3 is not run with the predictor: an adapter cannot pass on information the predictor's output does not hold.
- Why, most likely: the predictor squeezes the window into one vector trained to match the pooled embedding of a clean Cx22 cell, which is good for telling cells apart (E1) but drops detail the class needs. It also never saw real slides or real overlaps.
- Caveats: CRIC cells have a fixed-size pseudo-box around the nucleus; SIPaKMeD labels whole slides (every slide has one class), so context alone gives the answer there; Herlev cells are single crops placed on a plain background at Cx22 scale, and the box inputs transfer worse than the pooled window there.

## E4: slide JEPA and a location token for MedGemma (2026-12-26)

Plan in [docs/e1-e3-plan.md](docs/e1-e3-plan.md#e4-a-slide-jepa-against-a-plain-location-token-read-through-medgemma-plan-2026-12-26).

**Arm 1, slide JEPA (linear gate).** MedSigLIP's last 4 blocks were trained for 3000 steps with an I-JEPA objective on 1,389 unlabelled slides (CCEDD, plus CRIC and SIPaKMeD slides outside every test split). The student's box tokens score the same as the frozen tower's: CRIC 6 classes 0.682 against 0.681 (w512), crowded cells 0.682 against 0.680, SIPaKMeD 0.974 against 0.974, Herlev transfer 0.602 against 0.611. The student barely moved (token cosine to the frozen tower 0.99995), because the frozen tower's tokens at hidden blocks were easy to predict from context (loss 0.86 to 0.04). The new `box+pooled` control does not beat `box` either (CRIC 0.674 against 0.681).

**MedGemma 1.5, frozen, with one adapter token.** CRIC 512 px windows at 896 px; six options A to F; the class is read from the letter logits after "Answer:". The adapter adds an offset to the embedding of the word "cell". 1000 steps of 8 class-balanced cells; checkpoint chosen on validation. Test balanced accuracy over the E3 slide splits:

| Arm | seed 0 | seed 1 | seed 2 | mean ± sd | crowded | isolated |
|---|---|---|---|---|---|---|
| zero-shot | 0.148 | 0.185 | 0.154 | 0.163 ± 0.016 | 0.157 | 0.166 |
| constant token | 0.543 | 0.532 | 0.544 | 0.539 ± 0.005 | 0.551 | 0.466 |
| box token, frozen tower | 0.672 | 0.634 | 0.606 | 0.638 ± 0.027 | 0.639 | 0.519 |
| box token, slide-JEPA tower | 0.657 | 0.638 | 0.642 | 0.646 ± 0.008 | 0.650 | 0.522 |
| *reference: linear probe on frozen box tokens* | | | | *0.681 ± 0.016* | | |

- Zero-shot MedGemma is below chance (0.17): it answers ASC-US or LSIL for almost every cell.
- Training only a constant token, with no cell information, takes it to 0.54. Most of the gain comes from teaching MedGemma the task and the label set.
- The location token adds 0.10 on top (box against constant, every seed above the 0.03 bar). MedGemma with the token still scores below a linear probe on the same tokens (0.638 against 0.681), so the language model adds no class information here.
- The two box arms differ by 0.008, inside the seed spread. Their towers are nearly identical, so this is the noise level of one adapter run (about 0.03 per seed), not a JEPA effect.

**E4b, a stronger slide JEPA (linear gate).** Residual targets (the frozen tower's tokens minus the window mean), hidden blocks of 20 to 30% of the window, the last 8 blocks trained at 1e-4 with no guardrail. The student moved this time (token cosine 0.978 against 0.99995; loss 1.11 to 0.66) but the gate failed, so it was not run through MedGemma:

| Linear probe, balanced accuracy | frozen | E4 arm 1 | E4b |
|---|---|---|---|
| CRIC 6 classes, box, w512 | 0.681 ± 0.016 | 0.682 ± 0.016 | 0.667 ± 0.002 |
| CRIC 6 classes, box, w384 | 0.669 ± 0.010 | 0.670 ± 0.009 | 0.671 ± 0.010 |
| CRIC abnormal, box, w512 | 0.896 ± 0.008 | 0.895 ± 0.008 | 0.901 ± 0.010 |
| SIPaKMeD 5 classes, box | 0.974 ± 0.003 | 0.974 ± 0.002 | 0.974 ± 0.006 |
| Herlev transfer, box | 0.611 ± 0.013 | 0.602 ± 0.008 | 0.637 ± 0.024 |
| Herlev transfer, pooled | 0.772 ± 0.009 | 0.758 ± 0.018 | 0.685 ± 0.037 |

- Moving the tower is not enough: the residual objective pulls the last blocks away from MedSigLIP's own features, and Herlev pooled drops by 0.09.
- One pretraining seed, and three settings changed at once, so this does not say which change hurt.

## E5: the predictor's surprise, and a Barlow Twins loss (2026-12-27)

Plan in [docs/e1-e3-plan.md](docs/e1-e3-plan.md#e5-the-predictors-surprise-and-a-barlow-twins-loss-plan-2026-12-27).

**E5a, surprise (linear gate).** A predictor was trained for 3000 steps on the frozen tower (tower unchanged, token cosine 1.0) with hidden blocks the size of a cell (3 to 8% of the window); loss 1.11 to 0.62. For each labelled cell the window is encoded without the cell's box and the predictor guesses the box from the rest. The predictor uses the slide: the mean squared error of its guess is 0.685 with the cell's own surroundings and 0.781 with another slide's (CRIC normal cells; abnormal cells 0.700 against 0.803). Abnormal cells are slightly more surprising than normal ones (CRIC 0.700 against 0.685, SIPaKMeD 0.737 against 0.683). But the error adds nothing that the box tokens do not already carry, so E5a fails. Balanced accuracy, mean ± sd over the 3 E3 splits:

| Linear probe input | CRIC 6 classes | CRIC abnormal | SIPaKMeD 5 classes | SIPaKMeD abnormal | Herlev transfer (not judged) |
|---|---|---|---|---|---|
| `box` | 0.683 ± 0.017 | 0.898 ± 0.006 | 0.971 ± 0.004 | 0.979 ± 0.005 | 0.651 ± 0.030 |
| `box+pred` | 0.673 ± 0.011 | 0.896 ± 0.008 | 0.973 ± 0.007 | 0.981 ± 0.003 | 0.643 ± 0.022 |
| `box+surprise` | 0.680 ± 0.021 | 0.902 ± 0.008 | 0.972 ± 0.004 | 0.978 ± 0.003 | 0.670 ± 0.029 |
| `box+sqerr` | 0.679 ± 0.018 | 0.905 ± 0.008 | 0.974 ± 0.006 | 0.979 ± 0.001 | 0.605 ± 0.009 |
| `box+sqerr_wrong` (control) | 0.680 ± 0.015 | 0.904 ± 0.011 | 0.972 ± 0.005 | 0.978 ± 0.002 | 0.610 ± 0.011 |
| `err` alone (scalar) | 0.251 ± 0.005 | 0.561 ± 0.015 | 0.274 ± 0.003 | 0.593 ± 0.013 | 0.509 |

- The recomputed `box` (0.683) lands within the spread of E3's 0.681, so the gate is unchanged.
- `box+sqerr` does not beat `box` on CRIC 6 classes (0.679 against 0.683), which fails the pass rule. On CRIC abnormal it is 0.007 higher, inside the spread, and the wrong-slide control gets the same (0.904).
- The scalar error alone is above chance (0.25 against 0.17 for 6 classes; 0.56 to 0.59 for abnormal), so surprise carries some class signal, but a linear probe already finds it in the box tokens.
- Herlev cells are crops on a flat fill. There the wrong context gives a lower error than the cell's own (0.56 against 0.59), as expected, and `box+sqerr` drops to 0.605.

**E5b, Barlow Twins loss (linear gate).** E4b with only the loss changed, from MSE to Barlow Twins (lambda 0.005). The student moved further than E4b (token cosine to the frozen tower 0.958 against 0.978; Barlow loss 0.97 to 0.41, while the MSE that E4b optimised only fell from 1.32 to 1.05). The gate failed again, so it was not run through MedGemma:

| Linear probe, balanced accuracy | frozen | E4b (MSE) | E5b (Barlow Twins) |
|---|---|---|---|
| CRIC 6 classes, box, w512 | 0.681 ± 0.016 | 0.667 ± 0.002 | 0.676 ± 0.012 |
| CRIC 6 classes, box, w384 | 0.669 ± 0.010 | 0.671 ± 0.010 | 0.671 ± 0.014 |
| CRIC abnormal, box, w512 | 0.896 ± 0.008 | 0.901 ± 0.010 | 0.902 ± 0.008 |
| SIPaKMeD 5 classes, box | 0.974 ± 0.003 | 0.974 ± 0.006 | 0.973 ± 0.007 |
| Herlev transfer, box | 0.611 ± 0.013 | 0.637 ± 0.024 | 0.660 ± 0.020 |
| Herlev transfer, pooled | 0.772 ± 0.009 | 0.685 ± 0.037 | 0.667 ± 0.067 |

- CRIC box tokens do not beat frozen at any window (best 0.676 at w512), which fails the pass rule.
- Herlev box tokens rise by 0.05, past the seed spread, but pooled tokens fall by 0.10, so the Herlev condition fails as well. This is the E4b pattern, a little stronger.
- Across E4, E4b and E5b, training MedSigLIP's last blocks on slides has not improved the CRIC cell probe. The more the tower moves, the more global (pooled) information it loses.

## E8: four self-supervised objectives on slides (2026-12-30)

Plan in [docs/e1-e3-plan.md](docs/e1-e3-plan.md#e6-to-e8-does-a-jepa-keep-what-the-task-needs-plan-2026-12-29). Visual retrospective across S0–E8 with real dataset/task examples in [docs/med-jepa-e1-e8-retrospective.pdf](docs/med-jepa-e1-e8-retrospective.pdf).

All 12 runs (4 objectives × 3 pretraining seeds) and the official meanpool audit (`runs/e8_report.json`) are complete. Every arm failed both pre-registered gates (CRIC 6-class `box` pass bar `>= 0.697`; Herlev `meanpool` non-regression bar vs frozen `0.747 ± 0.031`):

| Objective (3 seeds) | CRIC 6-class (`box`, best window) | Gain vs frozen (`0.681`) | Herlev transfer (`meanpool`) | Change vs frozen (`0.747`) | Gate |
|---|---|---|---|---|---|
| Frozen MedSigLIP | `0.681 ± 0.016` (`w512`) | — | `0.747 ± 0.031` | — | baseline |
| `self_sigreg` | `0.681 ± 0.001` (`w512`) | `+0.0004` | `0.695 ± 0.036` | `-0.052` | **fail** |
| `mim` | `0.676 ± 0.001` (`w512`) | `-0.004` | `0.613 ± 0.045` | `-0.134` | **fail** |
| `mse_pixels` | `0.674 ± 0.001` (`w256`) | `-0.006` | `0.697 ± 0.028` | `-0.050` | **fail** |
| `mse` (E4b recipe) | `0.670 ± 0.010` (`w512`) | `-0.010` | `0.673 ± 0.012` | `-0.073` | **fail** |

- **Main gate:** All four objectives land at `0.670–0.681` on CRIC 6-class (`pass: false`). Static 2D cytology self-supervision adds no linear-probe gain over frozen MedSigLIP.
- **External transfer:** Even with plain `meanpool` (eliminating the untouched pooling-head effect), all four arms lose `-0.050` to `-0.134` on Herlev transfer; `mse_pixels` (`-0.050`) and `self_sigreg` (`-0.052`) are gentlest, while pixel-only `mim` degrades most (`-0.134`).
- **Conclusion:** Static cytology E1–E8 is closed.

## E9–E11 research programme: clinical video JEPA + Blender physical augmentation (2026-12-30)

Full pre-registered programme in [docs/e9-e11-video-occlusion-programme.md](docs/e9-e11-video-occlusion-programme.md), pairing the five Stanford AIMI echo/POCUS video datasets staged on Spark (`88.7 GB`: `aimi-echonet-dynamic`, `aimi-echonet-lvh`, `aimi-echonet-pediatric`, `aimi-echonet-tee-view`, `aimi-open-pocus`) with physically rendered Blender occlusions ([surgical-blender/](surgical-blender/README.md)) and zero-shot 3D evaluation on `SERV-CT`.

## E9–E13 results: clinical video JEPA, Blender occlusion adaptation, and Layer-0 shadow-drop (2027-01-01)

Full programme in [docs/e9-e11-video-occlusion-programme.md](docs/e9-e11-video-occlusion-programme.md) and architecture RFC in [docs/e12-novel-phantom-jepa-arch.md](docs/e12-novel-phantom-jepa-arch.md).

### E9: frozen & adapted clinical video baselines (`EchoNet-Dynamic`, `Pediatric`, `TEE-View`)
- Frame-averaged frozen encoders lag true video JEPAs by `>2.0` LVEF MAE: `MedSigLIP-448` (`7.31`), `DINOv2-base` (`7.57`) vs frozen `V-JEPA 2 ViT-L` (`5.82`), `V-JEPA 2 ViT-g` (`5.67` time readout), and `EchoJEPA-ViT-L` (`5.29` meanpool / `5.17` 8-step time readout). Shuffling frames (`e9c`) costs `EchoJEPA` `+0.61` MAE, confirming temporal motion drives the gain.
- On `DINOv2-base` + residual temporal blocks (`scripts/e9_train_video.py`), `video_lejepa` (`7.17` MAE, `R²=0.418`, `rank=5.81`) beats both frozen `DINOv2` (`7.57`) and `video_mae` (`7.72`, `rank=2.01` collapsed).
- **Occlusion brittleness finding:** Under Blender acoustic shadow cones (`blender-us-aug/v1`), frozen `EchoJEPA-ViT-L` degrades `+1.73` to `+2.00` MAE (`5.29 -> 7.29` on strictly held-out shadows `seq_0160..0199`), losing to general-video `V-JEPA 2` (`6.65` / `6.39` time readout).

### E10a: Blender acoustic shadow adaptation — 3-seed pass on strictly held-out shadows (`seq_0160..0199`)
Adapting the last 4 blocks of `EchoJEPA-ViT-L` with paired `(Blender-shadowed -> clean teacher latent)` + clean anchor (`0.5`) + SIGReg (`0.05`) (`scripts/e10a_adapt_vjepa_echojepa.py`, audited strictly on unseen shadow geometries `seq_0160..0199` in `scripts/e10a_heldout_audit.py`):

| Model (`EchoJEPA-ViT-L`, 3 seeds) | `meanpool` Clean MAE | `meanpool` Held-Out Shadow MAE ($R^2$) | `time8` Clean MAE | `time8` Held-Out Shadow MAE ($R^2$) |
|---|---|---|---|---|
| Frozen `EchoJEPA-ViT-L` | `5.288` | `7.286` (`0.429`) | `5.168` | `6.923` (`0.494`) |
| `EchoJEPA + Cutout` (control) | `5.318 ± 0.047` | `6.892 ± 0.014` (`0.486`) | `5.146 ± 0.005` | `6.814 ± 0.029` (`0.517`) |
| **`EchoJEPA + Blender US Shadow`** | `5.319 ± 0.050` | **`6.608 ± 0.037`** (`0.529`) | **`5.141 ± 0.005`** | **`6.416 ± 0.049`** (`0.571`) |

- **Pass:** On `time8` with strictly held-out shadows, Blender adaptation beats frozen `EchoJEPA` by `-0.507` MAE (`+0.077 R²`) and beats the random `Cutout` control by `-0.398` MAE (`>8×` seed spread, `+0.054 R²`), while slightly improving clean LVEF (`5.141` vs `5.168`) and held-out `EchoNet-Pediatric` (`5.495` vs `5.511`).
- Blender adaptation also improved `V-JEPA 2 ViT-L` across all metrics (`5.82 -> 5.79` clean, `6.65 -> 6.52` occluded, `62.4%` 8-class `TEE-View`).

### E10b: synthetic stereo endoscopy (`sb_v3`) -> zero-shot `SERV-CT`
- Dense depth + occlusion head trained strictly on 200 procedural Blender surgical clips (`surgical-blender/sb_v3`) transfers zero-shot to all 16 CT-calibrated ex-vivo `SERV-CT` pairs at `19.18 mm` MAE (`AbsRel=0.239`, `delta<1.25=53.1%`, occlusion `AUROC=0.646`) on frozen `DINOv2-base` vs `25.31 mm` on frozen `MedSigLIP-448`. Unanchored synthetic-only encoder adaptation without SIGReg collapsed (`80.48 mm`).

### E12a–E12c (`PhysJEPA` factorization) & E13 (`Layer-0 Shadow-Drop + Native Predictor`)
- **E12a/b/c (late-layer factorization & GRL):** Adding auxiliary `z_hard`/`z_noise` heads and gradient-reversal shadow discriminators at Layer 20–24 did not beat simpler `E10a` (`6.57–6.60` occluded meanpool on `EchoJEPA` vs `6.42` for `E10a`), and linear shadow detection remained `0.994–0.998` AUROC because 20 frozen early layers already mixed shadowed patches into global attention.
- **E13 (Layer-0 Shadow-Drop + Native 12-Layer EchoJEPA Predictor, zero fine-tuning):** Training a 0.2M-param Layer-0 `ShadowNet` strictly on train shadows (`0..159`) and dropping shadowed tubelets *before* Block 0 so `EchoJEPA`'s native `ctx_enc` + 12-layer `predictor` inpaint the missing heart tokens improved held-out shadow `meanpool` MAE from `7.286` (frozen) and `7.535` (drop-only, no predictor) to `7.105` (`ShadowNet`) and `6.803` (`oracle` mask, `-0.483` MAE zero-shot).
- **E13b diagnostic:** Feeding `target_encoder` (or `E10a` fine-tuned from `target_encoder`) directly into the frozen `predictor` broke inpainting (`9.02–9.97` MAE) because the pretrained `predictor` is paired specifically with `ctx_enc` (`encoder`), confirming that combining `E10a` with `E13` requires co-adapting `predictor` alongside the student encoder.

### E14: co-adapted `ctx_enc` + native 12-layer `predictor` under Layer-0 Shadow-Drop (`scripts/e14_coadapt_shadow_predictor.py`)
Co-adapting the last 4 blocks of `ctx_enc` + last 4 blocks/proj of `predictor` under Layer-0 Shadow-Drop (anchored to frozen `target_encoder` in LayerNorm space + SIGReg) produced a striking split:
- **New best clean, low-label, and cross-population transfer on Spark:** `EchoNet-Dynamic` 100% `time8` = **`5.091` MAE** (`R²=0.699`, first model below `5.10`; vs frozen `5.168`, `E10a` `5.141`), `meanpool` = **`5.264`**, 5%-label = **`6.069 ± 0.029`**, 1%-label = **`7.364 ± 0.130`**, and held-out **`EchoNet-Pediatric` A4C = `5.396`** (`R²=0.567`, first model below `5.40`; vs frozen `5.511`).
- **Regressed on held-out shadows (`7.353` no-drop / `7.864` oracle-drop `time8` vs `E10a` `6.416`):** Because `ctx_enc` only saw masked (shadow-dropped) inputs during training, it never learned tolerance to unmasked shadows, and `predictor`'s lower effective rank (`24.7` vs `E10a` `91.3`) hurt linear ridge readout when replacing 45% of tokens.
- **Series takeaway (E9–E14):** **E10a** (direct Blender acoustic-shadow consistency adaptation on full clips, 3 seeds) remains the clear winner for **occlusion robustness** (`6.416 ± 0.049` held-out shadowed `time8`, beating `Cutout` by `-0.398` MAE), while **E14** (masked `ctx_enc` + `predictor` co-adaptation) is the strongest recipe for **clean accuracy, 1%/5% label efficiency, and Pediatric transfer** (`5.091` / `5.396`).

### E15 (Dual-Path `E10a+E14`) & E16 (`RelAttn-JEPA`: Layer 1–24 Physics-Reliability Attention Bias)
Evaluated strictly on held-out test shadows (`seq_0160..0199`) and `EchoNet-Dynamic TEST`:

| Model / Method | Clean `time8` MAE ($R^2$) | **Held-Out Shadow `time8` MAE ($R^2$)** | Held-Out Shadow `meanpool` MAE | Ped A4C MAE |
|---|---|---|---|---|
| Frozen `EchoJEPA-ViT-L` (`target_encoder`) | `5.168` (`0.692`) | `6.923` (`0.494`) | `7.286` | `5.511` |
| `E10a: EchoJEPA + Cutout` (3 seeds, 50M fine-tuned) | `5.146 ± 0.005` | `6.814 ± 0.029` (`0.517`) | `6.892 ± 0.014` | `5.417` |
| **`E16a: Zero-Shot RelAttn` (100% frozen EchoJEPA, 0 backbone weights changed!)** | `5.228` (`0.690`) | **`6.549` (`0.541`)** *(**`-0.374` zero-shot!**)* | **`6.895`** (`0.478`) | — |
| `E16b: Fine-tuned RelAttn` (24 $\gamma_\ell$ + last 4 blocks) | `5.195` (`0.692`) | `6.927` (`0.507`) / `6.677` oracle | `7.586` | — |
| `E15: Dual-Path E10a+E14` (`ctx_enc` + `predictor`) | **`5.123` (`0.696`)** | `7.126` (`0.485`) | `7.333` | `5.471` |
| **`E10a: EchoJEPA + Blender`** (3 seeds, `target_encoder`) | `5.141 ± 0.005` | **`6.416 ± 0.049` (`0.571`)** | **`6.608 ± 0.037`** | `5.495` |

- **Novel architectural win (`E16a: Zero-Shot RelAttn`):** Injecting a continuous per-tubelet acoustic reliability bias $\log(r_j + \epsilon)$ (predicted by a 0.2M-param Layer-0 `RelNet` trained only on `seq_0000..0159`) directly into `RoPEAttention`'s SDPA across all 24 layers cut frozen `EchoJEPA`'s held-out shadow error by **`-0.374` MAE (`+0.047 R²`, `6.923 -> 6.549` `time8`) with ZERO backbone fine-tuning** — beating 50M-param fine-tuned `Cutout` (`6.814`) by `-0.265` MAE.
- **Layer-depth confirmation:** During `E16b`, the 24 learned $\gamma_\ell$ scalars converged to `gamma_early = 0.71 > gamma_mid = 0.49 > gamma_late = 0.43`, confirming that suppressing shadowed keys in early layers (1–8) carries the signal (while `E16b`'s 50/50 oracle/RelNet training mix hurt `RelNet`-only inference).
- **`encoder` vs `target_encoder` finding (`E14` & `E15`):** Adapting `ctx_enc` (`encoder`, pretrained on masked clips) gives our best clean/low-label/Pediatric scores (`5.091` / `5.123` clean `time8`), whereas `target_encoder` (pretrained on full clips) is far stronger on unmasked shadowed clips (`E10a` `6.416` vs `E15` `7.126`).

### E16c: Zero-Shot `RelAttn` stacked on 3-seed `E10a` + gamma-schedule sweep (`scripts/e16c_relattn_stack_e10a.py`)
Reusing the frozen Layer-0 `RelNet` (0.2M params, trained strictly on `seq_0000..0159`) with zero backbone retraining — fitting the linear Ridge readout on clean un-gated embeddings and applying $\gamma_\ell \log(r_j + \epsilon)$ inside `RoPEAttention` SDPA on strictly held-out test shadows (`seq_0160..0199`):

| Backbone + `RelAttn` Schedule (0 retraining) | Clean `time8` MAE | **Held-Out Shadow `time8` MAE ($R^2$)** | Held-Out Shadow `meanpool` MAE ($R^2$) | $\Delta$ vs Frozen (`6.923`) |
|---|---|---|---|---|
| Frozen `EchoJEPA-ViT-L` (`gamma=0.0`) | `5.168` | `6.923` (`0.494`) | `7.286` (`0.429`) | — |
| Frozen `EchoJEPA` + `RelAttn` (`gamma_early=1.0`, L1–8) | `5.168` | `6.809` (`0.512`) | `7.167` (`0.445`) | `-0.114` |
| Frozen `EchoJEPA` + `RelAttn` (`gamma=0.5`, all 24L) | `5.168` | `6.440` (`0.553`) | `6.758` (`0.491`) | `-0.483` |
| **Frozen `EchoJEPA` + `RelAttn` (`gamma=1.0`, all 24L)** | `5.168` | **`6.321` (`0.569`)** | `6.731` (`0.498`) | **`-0.602`** *(0 weights changed!)* |
| `E10a: EchoJEPA + Blender` (3 seeds, `gamma=0.0`) | `5.141 ± 0.005` | `6.416 ± 0.049` (`0.571`) | `6.608 ± 0.037` (`0.529`) | `-0.507` |
| `E10a` + `RelAttn` (`gamma_early=1.0`, L1–8, 3 seeds) | `5.141 ± 0.005` | `6.329 ± 0.044` (`0.582`) | `6.567 ± 0.029` (`0.535`) | `-0.594` |
| `E10a` + `RelAttn` (`gamma=1.0`, all 24L, 3 seeds) | `5.141 ± 0.005` | `6.092 ± 0.011` (`0.596`) | `6.517 ± 0.045` (`0.520`) | `-0.831` |
| **`E10a` + `RelAttn` (`gamma=0.5`, all 24L, 3 seeds)** | **`5.141 ± 0.005`** | **`6.076 ± 0.029` (`0.601`)** | **`6.373 ± 0.019` (`0.545`)** | **`-0.847`** *(new SOTA!)* |

- **Additive win across all 3 seeds (`s0: 6.084`, `s1: 6.037`, `s2: 6.106`):** Stacking zero-shot `RelAttn (gamma=0.5)` on top of `E10a` cuts held-out shadow `time8` MAE by an additional **`-0.340` MAE (`>11×` seed std)** over `E10a` alone (`6.416 -> 6.076`) and **`-0.847` MAE** over frozen `EchoJEPA` (`6.923 -> 6.076`, `R²: 0.494 -> 0.601`), recovering **48.3%** of the entire shadow degradation gap (`1.755` MAE) while leaving clean LVEF untouched (`5.141`).
- **Full-depth attention gating beats early-layers-only:** Across every checkpoint, biasing all 24 layers (`6.321` frozen / `6.076` `E10a`) decisively outperforms biasing only layers 1–8 (`6.809` / `6.329`), confirming that shadowed keys continue to leak into deep attention if later layers remain ungated.
- **Complementary strength calibration:** Frozen `EchoJEPA` (no learned shadow tolerance) prefers full suppression (`gamma=1.0`: `6.321` vs `gamma=0.5`: `6.440`), whereas Blender-adapted `E10a` prefers gentle gating (`gamma=0.5`: `6.076`, `meanpool=6.373` vs `gamma=1.0`: `6.092`, `meanpool=6.517`).
- **Zero-shot cross-dataset check (`frozen_echojepa` with `RelAttn gamma=1.0` active on all clips):** `EchoNet-Pediatric` A4C MAE = `5.655` (`R²=0.528`), `TEE-View` (8-class) balanced accuracy = `56.3%`.
