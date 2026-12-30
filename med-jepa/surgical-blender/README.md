# Surgical Blender: Procedural Stereo Endoscopic Phantom Video Benchmark

Headless Blender generator for synthetic stereo endoscopic video with controlled dynamic occlusions (moving laparoscopic instrument + volumetric cautery smoke) and dense physical ground truth, formatted for direct zero-shot evaluation against **SERV-CT** (`Experiment_1`: 30° endoscope, `Experiment_2`: 0° straight endoscope; `720×576`).

## Motivation (Post-E8)

Experiments E4–E8 showed that self-supervised masked prediction on static 2D cervical cytology slides (CRIC, SIPaKMeD, Herlev) does not improve over frozen MedSigLIP (`0.681` balanced accuracy on CRIC 6-class), due to label-noise ceilings, static 2D texture sufficiency, and the untouched pooling-head shift ("Confused Editor").

To test whether video world models (JEPA / action-conditioned predictors) learn physical 3D persistence under occlusion, we need:
1. **Continuous video with ego-motion and dynamic occlusion** (tools crossing targets, volumetric smoke plumes, tissue pulsation).
2. **Exact physical ground truth** (mm depth, pixel segmentation, 3D target coordinates, and exact per-frame target visibility fraction).
3. **Zero-shot real-tissue transfer evaluation** on **SERV-CT** (16 CT-calibrated ex-vivo porcine stereo pairs with mm depth and occlusion masks).

## Related Work

- **VisionBlender** (Cartucho et al., *CMBBE: Imaging & Visualization*, 2021) — Blender add-on exporting synchronized stereo RGB, depth, disparity, segmentation, optical flow, and camera pose for robotic surgery CV benchmarks.
- **SurgicalBlender** (Xu et al.) — Synthetic and semi-synthetic robot-assisted surgical video with smoke, blood, vessel vibration, and tool occlusions.
- **LSD3K** (arXiv:2407.13132, 2024) — Blender-rendered non-homogeneous laparoscopic smoke composited onto `Cholec80` for paired desmoking.
- **SimCol3D** (Rau et al., *Medical Image Analysis*, 2024; arXiv:2307.11261) — CT-derived synthetic colon depth/pose benchmark evaluated on real colonoscopy.
- **SimuScope** (WACV) — Simulation + diffusion/LoRA refinement to narrow the endoscopic sim-to-real gap.
- **LapGym** (Scheikl et al., *JMLR*, 2023) & **BlenderProc** (Denninger et al.) — Soft-tissue simulation and procedural domain randomization.

## Outputs per Clip

Each clip directory contains:
- `left_rgb/0001.png`, `right_rgb/0001.png` — Stereo RGB (`720×576`)
- `clean_left_rgb/0001.png` — Paired unoccluded reference pass (tool and smoke hidden)
- `depth_left/0001.png` — 16-bit PNG scaled by `mm × 256` (exact SERV-CT `DepthL` encoding) + `0001.npy` (float32 meters)
- `seg_left/0001.png` — 8-bit class mask (`0=tissue`, `1=artery`, `2=lesion`, `3=surgical_clip`, `4=instrument`)
- `calibration.json` — Camera intrinsics, baseline, scope angle, and class map
- `occlusion_meta.json` — Per-frame 3D target coordinates, smoke density, tool pose, and exact `lesion_visible_frac`
- `contact_sheet.png` & `preview_left.mp4` — Visual summary strip and preview video

## Running on Spark (Queued via Runtrack + GCS)

```bash
# Build reproducible ARM64 container (keeps DGX OS untouched)
docker build -t surgical-blender:latest .

# Queue through sparkie run with live Runtrack logging and incremental GCS rsync
~/.local/bin/sparkie run --name "surgical-blender: 3-clip stereo occlusion pilot" -- \
  python3 ~/training/jepas-med/med-jepa/surgical-blender/run_job.py \
    --run-name sb_pilot_v1 --frames 24 --samples 16 --clips 3
```

Intermediate logs (`render.log`), manifests, and rendered clips sync incrementally after each clip to `gs://gavel-mrf-dev-sparkie/surgical-blender/<run_name>/` and register the dataset in Runtrack.
