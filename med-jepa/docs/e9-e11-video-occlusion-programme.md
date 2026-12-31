# E9 to E11 Research Programme: Temporal & Occlusion-Aware Medical Video JEPA with Blender Physical Augmentation

**Status:** Pre-registered research programme (2026-12-30)  
**Predecessor:** E1–E8 static cytology programme (closed; see [README.md](../README.md) and [docs/med-jepa-e1-e8-retrospective.pdf](med-jepa-e1-e8-retrospective.pdf))

---

## 1. Why We Pivot After E8

E8 finished all 12 runs (4 objectives × 3 seeds) plus the meanpool audit (`runs/e8_report.json`). Every arm failed both pre-registered gates:

| Arm (3 seeds) | CRIC 6-class `box` (`w512`) | Gain vs frozen (`0.681`) | Herlev `meanpool` | Change vs frozen (`0.747`) | Gate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Frozen MedSigLIP | `0.681 ± 0.016` | — | `0.747 ± 0.031` | — | baseline |
| `self_sigreg` | `0.681 ± 0.001` | `+0.0004` | `0.695 ± 0.036` | `-0.052` | **fail** |
| `mim` | `0.676 ± 0.001` | `-0.004` | `0.613 ± 0.045` | `-0.134` | **fail** |
| `mse_pixels` | `0.674 ± 0.001` | `-0.006` | `0.697 ± 0.028` | `-0.050` | **fail** |
| `mse` (E4b recipe) | `0.670 ± 0.010` | `-0.010` | `0.673 ± 0.012` | `-0.073` | **fail** |

Three structural conclusions carry forward into E9–E11:
1. **Static 2D cytology hit a label-noise and representation ceiling:** Frozen MedSigLIP already extracts what a linear probe can separate on single-frame Pap smears; self-supervised slide adaptation yields `≤ +0.0004` in-domain and hurts external transfer even after removing the untouched pooling head (`Herlev meanpool -0.050` to `-0.134`).
2. **Spatial block masking on static frames is either too easy or destructive:** `self_sigreg` drove predictor loss near zero (`~0.01`) without learning task-useful features, while pixel-only `mim` degraded external transfer most (`-0.134`).
3. **E6 (toy dials) showed what *does* separate methods — dynamic occlusion and unseen occluders:** Two-view LeJEPA preserved the faint target signal (`0.90` vs `0.72` random floor) where block-guessing I-JEPA dropped it (`0.56`), and *unseen occluders* broke every self-supervised arm.

**What changed on Spark today (2026-12-30):** We now have **88.7 GB of real clinical ultrasound/echocardiography video** staged on Spark and registered in Runtrack, alongside **CT-calibrated stereo endoscopy (`SERV-CT`)** and a verified **headless Blender procedural occlusion generator (`surgical-blender`)**:

| Dataset (Runtrack name) | Modality & Size | Role in E9–E11 |
| :--- | :--- | :--- |
| `aimi-echonet-dynamic` | Adult A4C echo video (`7.04 GB`) | E9/E10 pretraining + primary LVEF/EDV/ESV benchmark (100%, 5%, 1% labels) |
| `aimi-echonet-lvh` | Adult PLAX echo video (`73.79 GB`) | E9/E10 large-scale unlabelled pretraining + wall-thickness regression |
| `aimi-echonet-pediatric` | Pediatric A4C/PSAX echo (`2.51 GB`) | Held-out **cross-population transfer** test (replaces Herlev) |
| `aimi-echonet-tee-view` | Transesophageal echo views (`0.16 GB`) | Held-out **cross-probe / modality shift** test |
| `aimi-open-pocus` | Multi-organ handheld POCUS (`5.26 GB`) | Held-out **natural acoustic-shadow / POCUS generalization** test |
| `surgical-blender` (`sb_pilot_v1`+) | Procedural stereo endoscopic video + RGB/Depth/Seg/Occlusion GT | E10b/E11 controlled occlusion pretraining & exact hidden-state probing |
| `serv-ct` | 16 CT-calibrated ex-vivo stereo endoscopic pairs (`36.8 MB`) | Held-out **zero-shot sim-to-real 3D depth & occlusion** test |

*(Note: All Stanford AIMI datasets are used strictly under the AIMI non-commercial research use agreement; no AIMI data is redistributed.)*

---

## 2. Core Research Questions

1. **RQ1 (Real Clinical Video — E9):** On continuous clinical echocardiography video (`EchoNet-Dynamic` + `EchoNet-LVH`), does temporal JEPA pretraining beat frozen frame encoders (`MedSigLIP`, `DINOv2`) and a matched `Video-MAE` baseline in low-label regimes (`1%` and `5%` labels) while preserving or improving out-of-distribution transfer (`EchoNet-Pediatric`, `EchoNet-TEE-View`)?
2. **RQ2 (Blender Physical Occlusion Augmentation — E10):** Does augmenting clinical video with **physically rendered Blender occlusions** — (a) semi-synthetic acoustic shadow cones, sector dropout, and probe glare composited onto `EchoNet` / `Open-POCUS`, and (b) fully synthetic stereo endoscopy with moving instruments and volumetric smoke (`surgical-blender`) — measurably improve occlusion robustness on real clinical benchmarks (`Open-POCUS`, shadowed `EchoNet`, and zero-shot `SERV-CT` depth/occlusion)?
3. **RQ3 (Action/Pose-Conditioned Hidden-State Persistence — E11):** When a target structure is heavily occluded (`visible_frac < 0.2`), does conditioning a video JEPA predictor on camera/probe motion (`Δpose` or cardiac phase `Δt`) recover the hidden target's 3D state better than single-frame and unconditioned video baselines?

---

## 3. Experimental Plan & Pre-Registered Gates

### E9: Real Clinical Video JEPA Baseline (No Synthetic Augmentation)

**Goal:** Establish a clean, multi-seed real-video baseline on echocardiography before adding any Blender augmentation.

- **Pretraining data:** Unlabelled video clips from `aimi-echonet-dynamic` (official train split only) + `aimi-echonet-lvh` (train split only). Patient-level split hygiene enforced across all datasets.
- **Input clips:** `T = 16` frames sampled across one cardiac cycle (`stride = 2` at native fps, resized to `224×224`).
- **Pretraining objective (non-trivial spatio-temporal task):** Predict masked spatio-temporal tubes spanning `4–8` consecutive frames (`50–70%` masking ratio across diastole ↔ systole transitions), preventing the near-zero predictor loss seen in E8.
- **Arms (all 3 pretraining seeds):**
  1. `frozen_medsiglip` — Frame-wise frozen MedSigLIP (`meanpool` over spatial & temporal tokens; **never** uses an untouched pooling head).
  2. `frozen_dinov2` — General vision ViT control (`meanpool`).
  3. `video_mae` — Mandatory pixel-reconstruction baseline (same backbone, masking ratio, compute budget).
  4. `video_lejepa` — Temporal LeJEPA with SIGReg covariance/variance regularization.
  5. `video_jepa_pixels` — Temporal latent JEPA + lightweight auxiliary pixel decoder (gentlest on OOD transfer in E8).
- **Evaluation gates (linear/ridge probe on frozen `meanpool` clip embeddings; 3 seeds):**
  - **Primary in-domain:** `EchoNet-Dynamic` LVEF regression (MAE in percentage points, $R^2$) at **1%**, **5%**, and **100%** labelled train clips.
  - **Secondary in-domain:** `EchoNet-LVH` interventricular septum / posterior wall thickness MAE.
  - **Cross-population transfer:** `EchoNet-Pediatric` LVEF MAE (A4C and PSAX).
  - **Cross-probe transfer:** `EchoNet-TEE-View` balanced accuracy.
- **Pre-registered pass rule for E9:**
  - At least one JEPA arm beats **both** `frozen_medsiglip` and `video_mae` on **5%-label `EchoNet-Dynamic` LVEF MAE** by `> 1 × combined spread` (`max(split_sd, seed_sd)`), **and**
  - Does not degrade `EchoNet-Pediatric` LVEF MAE or `EchoNet-TEE-View` balanced accuracy by more than `1 × spread` relative to `frozen_medsiglip`.

---

### E10: Blender-Augmented Medical Video (Semi-Synthetic Ultrasound + Synthetic Endoscopy)

**Goal:** Directly test whether physically grounded Blender occlusions solve the "unseen occluder" failure mode observed in E6 and improve real-world robustness & sim-to-real transfer.

#### E10a — Semi-Synthetic Ultrasound Occlusion Augmentation (`blender-us-aug`)
Following the semi-synthetic compositing paradigm of `LSD3K` (arXiv:2407.13132) and `SurgicalBlender`:
- **Blender asset pack:** Render a bank of **2,000+ physically parameterized 2D/temporal ultrasound artifact & occlusion overlays** in headless Blender (Dockerized on Spark):
  - Moving **acoustic shadow cones** (rib/bone attenuation wedges sweeping across the fan sector with realistic soft penumbra).
  - **Air-gap / probe-lift sector dropout** (partial-contact blackouts moving across frames).
  - **Near-field reverberation / specular clutter** bands.
- **Training comparison (3 seeds, starting from the winning E9 architecture):**
  - `e9_best` (clean clinical video only)
  - `e10a_pixel_cutout` (control: standard random rectangular Cutout / Erasing — tests whether Blender physics actually beats dumb masking!)
  - `e10a_blender_aug` (paired Blender acoustic shadow + dropout compositing, where the JEPA target is the **unoccluded** clip latent and the context is the **Blender-occluded** clip — a direct video analogue of E1's hidden-target prediction).
- **Pre-registered pass rule for E10a:**
  1. **Zero clean regression:** `e10a_blender_aug` stays within `0.5 × spread` of `e9_best` on clean `EchoNet-Dynamic` and `EchoNet-Pediatric` LVEF MAE.
  2. **Occlusion robustness gain:** On held-out shadowed `EchoNet-Dynamic` clips (20–40% sector occlusion) **and** naturally shadowed `Open-POCUS` clips, `e10a_blender_aug` reduces error degradation by `≥ 15%` relative to `e9_best` **and** beats the `e10a_pixel_cutout` control by `> 1 × spread`.

#### E10b — Fully Synthetic Stereo Endoscopy → Zero-Shot `SERV-CT` Transfer (`surgical-blender`)
- **Dataset scale-up (queued via `sparkie run` → GCS `gs://gavel-mrf-dev-sparkie/surgical-blender/`):**
  - Scale `sb_pilot_v1` (3 clips × 24 frames, verified on Spark) → **`sb_v3`** (`300` randomized clips × `32` frames = `9,600` stereo pairs, `720×576`):
    - Both `30°` and `0°` virtual endoscopes (matching `SERV-CT` `Experiment_1` and `Experiment_2`).
    - Randomized tissue fold geometry, mucosal/vascular shading, specular wetness, lesion/artery/clip placement, breathing/pulsation, instrument occlusion trajectories, and volumetric cautery smoke (`0.0–0.8`).
    - Exact ground truth per frame: `left_rgb`, `right_rgb`, `clean_left_rgb`, 16-bit `mm × 256` `depth_left` (exact `SERV-CT` `DepthL` format), class `seg_left`, and `occlusion_meta.json` (`lesion_visible_frac`, 3D camera-space coords).
- **Training & zero-shot transfer test (3 seeds):**
  - Pretrain / adapt encoder on `surgical-blender` (`sb_v3`) using paired `(occluded_clip → clean_clip_latent)` + temporal JEPA, compared against `frozen_medsiglip`, `frozen_dinov2`, and `video_mae` on `sb_v3`.
  - Fit a lightweight linear/DPT depth + occlusion head on `sb_v3` train split, then evaluate **strictly zero-shot on `SERV-CT`** (all 16 ex-vivo CT-calibrated stereo pairs).
- **Pre-registered pass rule for E10b:**
  - Beats `frozen_medsiglip` and `video_mae` on zero-shot `SERV-CT` **mm depth MAE** (in mm) and **occlusion-region AUROC** across both `Experiment_1` (30°) and `Experiment_2` (0°), over 3 seeds.

---

### E11: Pose/Action-Conditioned Hidden-State Persistence (Stage-Gated)

**Trigger condition:** Only executes if **E9** or **E10** passes its pre-registered gate.

- **Task:** Given frames `t-4 ... t` where the target lesion/vessel becomes heavily occluded at frame `t` (`lesion_visible_frac < 0.2` behind instrument or dense smoke in `surgical-blender`, or mid-cycle shadowing in `EchoNet`), condition the JEPA predictor on camera/probe motion (`Δpose` from Blender extrinsics or cardiac phase `Δt`) to predict:
  1. Target 3D camera-space coordinates `(x, y, z)` in mm while occluded.
  2. Target presence / class / depth map behind the occluder (evaluated against `clean_left_rgb` and `depth_left` ground truth).
- **Pass rule:** Action/pose-conditioned predictor reduces occluded 3D localization error (mm) by `≥ 20%` over single-frame encoders and `≥ 10%` over unconditioned temporal JEPA.

---

## 4. Permanent Engineering Rules (Carried Forward from E6–E8)

1. **No untouched pooling heads:** Every transfer evaluation uses `meanpool` or a freshly fitted probe — never a frozen pretrained pooling head on adapted patch tokens.
2. **Three pretraining seeds minimum:** Report `mean ± sd` across 3 pretraining seeds; combine pretraining-seed and split-seed spread via `max(split_sd, seed_sd)`.
3. **Mandatory non-JEPA controls:** Every JEPA arm is judged alongside frozen encoders (`MedSigLIP`, `DINOv2`), a matched `MAE` pixel baseline, and (for E10a) a dumb `Cutout` augmentation control.
4. **Collapse & triviality guard:** Log predictor loss, token cosine drift from initialization, and fp32 effective rank (`rank_residual`) every 500 steps; flag any arm whose predictor loss collapses below `0.05`.
5. **Runtrack + GCS hygiene:** Every Blender generation batch and training run is queued via `sparkie run`, logs step metrics to Runtrack (`http://127.0.0.1:8765`), and syncs intermediate logs, manifests, and checkpoints to `gs://gavel-mrf-dev-sparkie/`.

---

## 5. Immediate Execution Sequence Once This PR Is Approved

1. **Week 1 (E9):** Write `medjepa` video dataloader for `aimi-echonet-dynamic` / `pediatric` / `tee-view` / `open-pocus` (patient-level splits) and run the frozen `MedSigLIP` + `DINOv2` + `Video-MAE` baselines on Spark first, then 3-seed `video_lejepa` and `video_jepa_pixels`.
2. **Week 2 (E10a & E10b):**
   - Build `blender-us-aug` (2,000 acoustic shadow/dropout overlays) and run the E10a occlusion comparison (`e9_best` vs `cutout` vs `blender_aug`).
   - Queue `sb_v3` (300 stereo surgical clips) on Spark via `sparkie run` → GCS and run the E10b zero-shot `SERV-CT` transfer eval.
3. **Week 3 (E11 — conditional):** If E9 or E10 passes, add `Δpose` / `Δt` conditioning and evaluate hidden-target 3D persistence under heavy occlusion.
