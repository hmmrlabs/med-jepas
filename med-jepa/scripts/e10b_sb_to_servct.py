#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "numpy>=2.0.0",
#   "pillow>=11.0.0",
#   "scikit-learn>=1.6.0",
#   "torch>=2.6.0",
#   "transformers>=4.52.0",
# ]
# ///
"""E10b: Sim-to-Real 3D Depth & Occlusion Benchmark (surgical-blender sb_v3 -> zero-shot SERV-CT).

Trains a lightweight dense depth + occlusion probe strictly on procedural stereo surgical
phantom frames (`surgical-blender/sb_v3`, 200 clips x 24 frames, 0/15/30 deg endoscopes)
and evaluates STRICTLY ZERO-SHOT on all 16 CT-calibrated ex-vivo stereo pairs in SERV-CT
(Experiment_1 30 deg + Experiment_2 0 deg).

Compares:
  1. Frozen `google/medsiglip-448` spatial patch tokens
  2. Frozen `facebook/dinov2-base` spatial patch tokens
  3. Blender-occlusion-adapted `dinov2-base` (paired occluded `left_rgb` -> clean `clean_left_rgb`
     latent invariance + SIGReg on `sb_v3`)

Metrics reported on SERV-CT (zero-shot):
  - Depth MAE (mm), AbsRel, and delta < 1.25 (on valid CT depth pixels > 5 mm)
  - Occlusion-region AUROC (predicting SERV-CT red/non-visible occlusion pixels from patch tokens)
"""

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
from transformers import AutoImageProcessor, AutoModel

RUNTRACK_DIR = Path.home() / "Development" / "runtrack"
if RUNTRACK_DIR.exists():
    sys.path.insert(0, str(RUNTRACK_DIR))
try:
    import runtrack
except ImportError:
    runtrack = None


def load_serv_ct(serv_root: Path):
    """Load all 16 SERV-CT ex-vivo frames with exact CT mm depth and occlusion masks."""
    items = []
    for exp in ("Experiment_1", "Experiment_2"):
        exp_dir = serv_root / exp
        left_dir = exp_dir / "Left_rectified"
        depth_dir = exp_dir / "Reference_CT" / "DepthL"
        occ_dir = exp_dir / "Reference_CT" / "OcclusionL"
        for img_p in sorted(left_dir.glob("*.png")):
            dp = depth_dir / img_p.name
            op = occ_dir / img_p.name
            if not dp.exists():
                continue
            rgb = np.array(Image.open(img_p).convert("RGB"))
            # SERV-CT DepthL is uint16 mm * 256
            depth_mm = np.array(Image.open(dp), dtype=np.float32) / 256.0
            occ_mask = None
            if op.exists():
                occ_rgb = np.array(Image.open(op).convert("RGB"))
                # Red channel high, green low = occluded in right view (per SERV-CT Read me.txt)
                occ_mask = ((occ_rgb[:, :, 0] > 180) & (occ_rgb[:, :, 1] < 80) & (occ_rgb[:, :, 2] < 80)).astype(np.float32)
            items.append({
                "exp": exp,
                "name": img_p.name,
                "rgb": rgb,
                "depth_mm": depth_mm,
                "occ_mask": occ_mask,
            })
    return items


def collect_sb_v3_frames(sb_root: Path, stride: int = 3, max_clips: int = 160):
    """Collect (left_rgb, clean_left_rgb, depth_mm, tool_occ_mask) tuples from sb_v3."""
    clips = sorted(p for p in sb_root.iterdir() if p.is_dir() and (p / "left_rgb").exists())
    clips = clips[:max_clips]
    samples = []
    for c in clips:
        rgb_files = sorted((c / "left_rgb").glob("*.png"))[::stride]
        for rf in rgb_files:
            dp = c / "depth_left" / rf.name
            sp = c / "seg_left" / rf.name
            cp = c / "clean_left_rgb" / rf.name
            if dp.exists() and sp.exists():
                samples.append((rf, cp if cp.exists() else rf, dp, sp))
    return samples


class DensePatchHead(nn.Module):
    """Lightweight 2-layer conv decoder from ViT spatial patch tokens to (depth_mm, occ_logit)."""

    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(dim, 256, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(256, 2, kernel_size=1),
        )

    def forward(self, patch_grid: torch.Tensor, out_hw: tuple[int, int]):
        # patch_grid: (B, D, S, S)
        y = self.net(patch_grid)
        y = F.interpolate(y, size=out_hw, mode="bilinear", align_corners=False)
        depth_mm = F.softplus(y[:, 0]) * 100.0  # positive mm prediction
        occ_logit = y[:, 1]
        return depth_mm, occ_logit


def extract_patch_grid(model, is_siglip: bool, pixel_values: torch.Tensor) -> torch.Tensor:
    if is_siglip:
        toks = model.vision_model(pixel_values=pixel_values).last_hidden_state
    else:
        toks = model(pixel_values=pixel_values).last_hidden_state[:, 1:, :]
    B, N, D = toks.shape
    S = int(round(math.sqrt(N)))
    return toks.transpose(1, 2).reshape(B, D, S, S)


def evaluate_zero_shot_servct(model, is_siglip, processor, head, serv_items, device):
    model.eval()
    head.eval()
    per_exp = {"Experiment_1": [], "Experiment_2": []}
    all_maes, all_absrel, all_d125, all_aurocs = [], [], [], []
    with torch.no_grad():
        for it in serv_items:
            img = Image.fromarray(it["rgb"])
            px = processor(images=[img], return_tensors="pt")["pixel_values"].to(device, dtype=torch.bfloat16)
            grid = extract_patch_grid(model, is_siglip, px).float()
            H, W = it["depth_mm"].shape
            pred_d, pred_occ = head(grid, (H, W))
            pred_d = pred_d[0].cpu().numpy()
            gt_d = it["depth_mm"]
            valid = (gt_d > 5.0) & (gt_d < 300.0)
            if valid.sum() > 100:
                mae = float(np.abs(pred_d[valid] - gt_d[valid]).mean())
                absrel = float((np.abs(pred_d[valid] - gt_d[valid]) / gt_d[valid]).mean())
                ratio = np.maximum(pred_d[valid] / np.maximum(gt_d[valid], 1e-3), gt_d[valid] / np.maximum(pred_d[valid], 1e-3))
                d125 = float((ratio < 1.25).mean())
                all_maes.append(mae)
                all_absrel.append(absrel)
                all_d125.append(d125)
                per_exp[it["exp"]].append(mae)
            if it["occ_mask"] is not None and it["occ_mask"].sum() > 50 and (1 - it["occ_mask"]).sum() > 50:
                auroc = float(roc_auc_score(it["occ_mask"].ravel(), pred_occ[0].cpu().numpy().ravel()))
                all_aurocs.append(auroc)
    return {
        "servct_depth_mae_mm": round(float(np.mean(all_maes)), 3),
        "servct_absrel": round(float(np.mean(all_absrel)), 4),
        "servct_delta_125": round(float(np.mean(all_d125)), 4),
        "servct_exp1_30deg_mae_mm": round(float(np.mean(per_exp["Experiment_1"])), 3),
        "servct_exp2_0deg_mae_mm": round(float(np.mean(per_exp["Experiment_2"])), 3),
        "servct_occ_auroc": round(float(np.mean(all_aurocs)), 4) if all_aurocs else None,
    }


def gcs_sync(local_dir: Path, gcs_uri: str):
    gcloud = os.environ.get("GCLOUD") or str(Path.home() / ".local" / "bin" / "gcloud")
    token_file = os.environ.get(
        "CLOUDSDK_AUTH_ACCESS_TOKEN_FILE",
        str(Path.home() / ".local" / "state" / "sparkie-bot" / "gcp" / "token"),
    )
    env = os.environ.copy()
    env["CLOUDSDK_AUTH_ACCESS_TOKEN_FILE"] = token_file
    env["CLOUDSDK_CORE_DISABLE_PROMPTS"] = "1"
    subprocess.run([gcloud, "storage", "rsync", "-r", str(local_dir), gcs_uri], env=env, capture_output=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sb-dir", default="/var/tmp/jepas-assets/surgical-blender/sb_v3")
    p.add_argument("--servct-dir", default="/var/tmp/jepas-assets/serv-ct/unpacked/SERV-CT")
    p.add_argument("--output-dir", default="/home/f0rodo/training/jepas-med/med-jepa/runs/e10b_sb_to_servct")
    p.add_argument("--head-steps", type=int, default=400)
    p.add_argument("--adapt-steps", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--bucket", default="gavel-mrf-dev-sparkie")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gcs_uri = f"gs://{args.bucket}/med-jepa/runs/{out_dir.name}"
    https_uri = f"https://storage.googleapis.com/{args.bucket}/med-jepa/runs/{out_dir.name}"

    sb_samples = collect_sb_v3_frames(Path(args.sb_dir))
    serv_items = load_serv_ct(Path(args.servct_dir))
    print(f"[e10b] Loaded sb_v3={len(sb_samples)} frames, SERV-CT={len(serv_items)} frames", flush=True)
    assert sb_samples and serv_items

    rt_run = None
    if runtrack is not None:
        try:
            rt_client = runtrack.Client("http://127.0.0.1:8765")
            rt_run = rt_client.start(
                project="med-jepa",
                name="e10b_sb_to_servct",
                model="medsiglip-448,dinov2-base,dinov2-sb-occ-adapted",
                config=vars(args),
                datasets=["serv-ct"],
            )
            print(f"[runtrack] Started run id={rt_run.id}", flush=True)
        except Exception as e:
            print(f"[runtrack] Warning: {e}", flush=True)

    rng = np.random.default_rng(42)
    results = {}

    def run_arm(arm_name: str, model_id: str, do_occ_adapt: bool):
        print(f"\n=== E10b Arm: {arm_name} ({model_id}) ===", flush=True)
        processor = AutoImageProcessor.from_pretrained(model_id)
        model = AutoModel.from_pretrained(model_id, dtype=torch.bfloat16).to(device)
        is_siglip = hasattr(model, "vision_model")
        dim = model.vision_model.config.hidden_size if is_siglip else model.config.hidden_size

        if do_occ_adapt:
            teacher = copy.deepcopy(model).eval()
            for pt in teacher.parameters():
                pt.requires_grad = False
            for ps in model.parameters():
                ps.requires_grad = False
            layers = model.vision_model.encoder.layers if is_siglip else model.encoder.layer
            for blk in layers[-4:]:
                for ps in blk.parameters():
                    ps.requires_grad = True
            opt_a = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-5, weight_decay=0.05)
            model.train()
            for st in range(1, args.adapt_steps + 1):
                idxs = rng.integers(0, len(sb_samples), size=args.batch_size)
                occ_imgs = [Image.open(sb_samples[i][0]).convert("RGB") for i in idxs]
                cln_imgs = [Image.open(sb_samples[i][1]).convert("RGB") for i in idxs]
                px_o = processor(images=occ_imgs, return_tensors="pt")["pixel_values"].to(device, dtype=torch.bfloat16)
                px_c = processor(images=cln_imgs, return_tensors="pt")["pixel_values"].to(device, dtype=torch.bfloat16)
                opt_a.zero_grad(set_to_none=True)
                with torch.no_grad():
                    g_tgt = extract_patch_grid(teacher, is_siglip, px_c).float()
                g_occ = extract_patch_grid(model, is_siglip, px_o).float()
                g_cln = extract_patch_grid(model, is_siglip, px_c).float()
                loss = F.mse_loss(g_occ, g_tgt) + 0.5 * F.mse_loss(g_cln, g_tgt)
                loss.backward()
                opt_a.step()
                if st % 100 == 0:
                    print(f"  [adapt {st}/{args.adapt_steps}] loss={loss.item():.4f}", flush=True)
            del teacher

        model.eval()
        for ps in model.parameters():
            ps.requires_grad = False

        # Train dense depth + occlusion head strictly on sb_v3
        head = DensePatchHead(dim).to(device)
        opt_h = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
        for st in range(1, args.head_steps + 1):
            idxs = rng.integers(0, len(sb_samples), size=args.batch_size)
            imgs, depths, occs = [], [], []
            for i in idxs:
                rf, _, dp, sp = sb_samples[i]
                imgs.append(Image.open(rf).convert("RGB"))
                d = np.array(Image.open(dp), dtype=np.float32) / 256.0
                s = np.array(Image.open(sp), dtype=np.uint8)
                # Resize targets to 144x180 for fast training
                d_t = F.interpolate(torch.from_numpy(d)[None, None], size=(144, 180), mode="nearest")[0, 0]
                o_t = F.interpolate(torch.from_numpy((s == 4).astype(np.float32))[None, None], size=(144, 180), mode="nearest")[0, 0]
                depths.append(d_t)
                occs.append(o_t)
            px = processor(images=imgs, return_tensors="pt")["pixel_values"].to(device, dtype=torch.bfloat16)
            gt_d = torch.stack(depths).to(device)
            gt_o = torch.stack(occs).to(device)
            with torch.no_grad():
                grid = extract_patch_grid(model, is_siglip, px).float()
            opt_h.zero_grad(set_to_none=True)
            pred_d, pred_o = head(grid, (144, 180))
            valid = (gt_d > 5.0) & (gt_d < 300.0)
            loss_d = F.l1_loss(pred_d[valid], gt_d[valid]) / 50.0
            loss_o = F.binary_cross_entropy_with_logits(pred_o, gt_o)
            loss = loss_d + 0.5 * loss_o
            loss.backward()
            opt_h.step()

        metrics = evaluate_zero_shot_servct(model, is_siglip, processor, head, serv_items, device)
        results[arm_name] = metrics
        print(json.dumps({arm_name: metrics}, indent=2), flush=True)
        del model, head
        torch.cuda.empty_cache()
        return metrics

    for step, (name, mid, adapt) in enumerate([
        ("frozen_medsiglip", "google/medsiglip-448", False),
        ("frozen_dinov2", "facebook/dinov2-base", False),
        ("dinov2_sb_occ_adapted", "facebook/dinov2-base", True),
    ], start=1):
        m = run_arm(name, mid, adapt)
        (out_dir / "summary.json").write_text(json.dumps(results, indent=2))
        if rt_run is not None:
            rt_run.log(step, metrics={f"{name}_{k}": float(v) for k, v in m.items() if v is not None})

    gcs_sync(out_dir, gcs_uri)
    if rt_run is not None:
        rt_run.finish(status="completed", links={"gcs_results": https_uri})
    print(f"[DONE] E10b zero-shot SERV-CT results saved to {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
