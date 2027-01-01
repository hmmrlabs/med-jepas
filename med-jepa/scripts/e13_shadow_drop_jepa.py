#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "av>=14.0.0",
#   "einops",
#   "gdown",
#   "numpy>=2.0.0",
#   "pillow>=11.0.0",
#   "scikit-learn>=1.6.0",
#   "timm",
#   "torch>=2.6.0",
#   "torchvision>=0.21.0",
# ]
# ///
"""E13: Layer-0 Shadow-Drop + Native Pretrained JEPA Predictor Inpainting.

Core architectural insight from E12a/E12b/E12c:
  - Trying to erase rib shadows at Layer 20 (after 20 frozen ViT layers already mixed
    shadowed patches into global self-attention) leaves shadow artifacts intact.
  - Instead, EchoJEPA was PRETRAINED to take unmasked context tubelets `masks_x` at Layer 0
    (`encoder(x, masks=masks_x)`) and use its pretrained 12-layer `predictor(z_ctx, masks_x, masks_y)`
    to inpaint the missing target tubelets `masks_y`!

Pipeline:
  1. Train a tiny, fast Layer-0 Rigid-Occluder Detector (`ShadowNet`, ~0.2M params) strictly on
     `seq_0000..0159` of `blender-us-aug/v1` (160 train shadows) to predict per-tubelet (8, 14, 14)
     shadow probability directly from raw ultrasound video pixels.
  2. Evaluate ZERO-SHOT (zero EchoJEPA backbone fine-tuning!) on EchoNet-Dynamic TEST with
     STRICTLY HELD-OUT Blender shadows (`seq_0160..0199`, 40 unseen shadow geometries),
     comparing 4 arms on BOTH `meanpool` and 8-step `time_readout`:
       (a) `frozen_baseline`             : Standard EchoJEPA(x_occ) — shadows enter Layer 0
       (b) `shadow_drop_only`            : Drop ShadowNet-flagged tubelets at Layer 0 (no predictor)
       (c) `shadow_drop_plus_predictor`  : Drop ShadowNet-flagged tubelets at Layer 0 + inpaint with
                                           EchoJEPA's pretrained 12-layer JEPA predictor!
       (d) `oracle_drop_plus_predictor`  : Same with exact ground-truth shadow mask (upper bound)
"""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

RUNTRACK_DIR = Path.home() / "Development" / "runtrack"
if RUNTRACK_DIR.exists():
    sys.path.insert(0, str(RUNTRACK_DIR))
try:
    import runtrack
except ImportError:
    runtrack = None


ECHO_CODE = "77208e1a8521c0e82f79579eebe4b22f46c5ccbd"
ECHO_SHA256 = "c1f43dfb2bac17a8fa15aabee2558e936e3f7e631c33ed369c15f90688adc3e0"


def decode_clip_frames(video_path: Path, num_frames: int = 16) -> list[np.ndarray]:
    frames = []
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        total = stream.frames
        if total and total > 0:
            idxs = set(np.linspace(0, max(total - 1, 0), num_frames, dtype=int).tolist())
            for i, frame in enumerate(container.decode(video=0)):
                if i in idxs:
                    frames.append(frame.to_ndarray(format="rgb24"))
                if len(frames) >= num_frames:
                    break
        else:
            all_f = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
            if all_f:
                idxs = np.linspace(0, len(all_f) - 1, num_frames, dtype=int)
                frames = [all_f[i] for i in idxs]
    if not frames:
        raise RuntimeError(f"Empty video: {video_path}")
    while len(frames) < num_frames:
        frames.append(frames[-1])
    return frames[:num_frames]


def apply_blender_occlusion_spatial(
    frames: list[np.ndarray], trans_u8: np.ndarray, clutter_u8: np.ndarray
) -> tuple[list[np.ndarray], np.ndarray]:
    """Return (occ_frames, hard_shadow_map (T, H_m, W_m) in [0, 1])."""
    out = []
    T = min(len(frames), trans_u8.shape[0])
    hard_maps = []
    for i in range(len(frames)):
        f = frames[i].astype(np.float32) / 255.0
        h, w = f.shape[:2]
        ti = i % T
        t_img = Image.fromarray(trans_u8[ti], mode="L").resize((w, h), resample=Image.BILINEAR)
        c_img = Image.fromarray(clutter_u8[ti], mode="L").resize((w, h), resample=Image.BILINEAR)
        trans = np.asarray(t_img, dtype=np.float32) / 255.0
        clut = np.asarray(c_img, dtype=np.float32) / 255.0
        occ = np.clip(f * trans[..., None] + clut[..., None], 0.0, 1.0)
        out.append((occ * 255.0).astype(np.uint8))
        hard_maps.append(1.0 - trans_u8[ti].astype(np.float32) / 255.0)
    return out, np.stack(hard_maps, axis=0)


def load_us_aug_split(aug_dir: Path, n_train: int = 160):
    """Strictly split blender-us-aug/v1 into train shadows (0..159) and HELD-OUT test shadows (160..199)."""
    seqs = sorted(aug_dir.glob("seq_*"))
    bank = []
    for s in seqs:
        tp, cp = s / "transmission.npy", s / "clutter.npy"
        if tp.exists() and cp.exists():
            bank.append((np.load(tp), np.load(cp)))
    return bank[:n_train], bank[n_train:]


def load_echonet_dynamic(root: Path):
    rows = {"TRAIN": [], "VAL": [], "TEST": []}
    with open(root / "FileList.csv") as fh:
        for r in csv.DictReader(fh):
            sp = r["Split"].strip().upper()
            if sp not in rows:
                continue
            fn = r["FileName"].strip()
            vp = root / "Videos" / (fn if fn.endswith(".avi") else f"{fn}.avi")
            if vp.exists():
                rows[sp].append((vp, float(r["EF"])))
    return rows


def load_echojepa_with_predictor(work: Path, device: str):
    """Load pinned EchoJEPA-ViT-L encoder, target_encoder, AND pretrained 12-layer predictor."""
    repo, ck = work / "EchoJEPA", work / "echojepa-vitl.pt"
    assert repo.exists() and ck.exists(), f"Expected cached EchoJEPA in {work}"
    with open(ck, "rb") as fh:
        digest = hashlib.file_digest(fh, "sha256").hexdigest()
    assert digest == ECHO_SHA256, f"EchoJEPA sha256 mismatch: {digest}"

    sys.path.append(str(repo))
    from src.models import predictor as pred_mod
    from src.models import vision_transformer as vit

    state_all = torch.load(ck, map_location="cpu", weights_only=True, mmap=True)
    clean_sd = lambda d: {k.replace("module.", "").replace("backbone.", ""): v for k, v in d.items()}

    enc_sd = clean_sd(state_all["encoder"])
    tgt_sd = clean_sd(state_all["target_encoder"])
    prd_sd = clean_sd(state_all["predictor"])

    # Context encoder (trained with masked inputs!) and target encoder (clean full-frame reference)
    ctx_enc = vit.vit_large(
        img_size=224, num_frames=16, patch_size=16, tubelet_size=2, uniform_power=True, use_rope=True
    )
    ctx_enc.load_state_dict(enc_sd, strict=True)
    ctx_enc = ctx_enc.to(device).eval()

    tgt_enc = vit.vit_large(
        img_size=224, num_frames=16, patch_size=16, tubelet_size=2, uniform_power=True, use_rope=True
    )
    tgt_enc.load_state_dict(tgt_sd, strict=True)
    tgt_enc = tgt_enc.to(device).eval()

    n_mask_toks = sum(1 for k in prd_sd if k.startswith("mask_tokens."))
    predictor = pred_mod.vit_predictor(
        img_size=(224, 224),
        patch_size=16,
        num_frames=16,
        tubelet_size=2,
        embed_dim=1024,
        predictor_embed_dim=384,
        depth=12,
        num_heads=12,
        uniform_power=True,
        use_mask_tokens=True,
        num_mask_tokens=n_mask_toks,
        use_rope=True,
    )
    predictor.load_state_dict(prd_sd, strict=True)
    predictor = predictor.to(device).eval()
    print(f"[echojepa] Loaded ctx_enc, tgt_enc, and 12-layer predictor (mask_tokens={n_mask_toks}, strict=True)", flush=True)
    return ctx_enc, tgt_enc, predictor


class Layer0ShadowNet(nn.Module):
    """Tiny Layer-0 3D ConvNet (~0.2M params) predicting per-tubelet (8, 14, 14) rigid-shadow prob."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(3, 32, kernel_size=(2, 4, 4), stride=(2, 4, 4)),  # (16,224,224) -> (8,56,56)
            nn.BatchNorm3d(32),
            nn.GELU(),
            nn.Conv3d(32, 64, kernel_size=(3, 4, 4), stride=(1, 4, 4), padding=(1, 0, 0)),  # -> (8,14,14)
            nn.BatchNorm3d(64),
            nn.GELU(),
            nn.Conv3d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.GELU(),
            nn.Conv3d(64, 1, kernel_size=1),
        )

    def forward(self, x_bcthw: torch.Tensor) -> torch.Tensor:
        # Returns logits (B, 8*14*14 = 1568)
        return self.net(x_bcthw).flatten(1)


def prep_echo_tensor(clips: list[np.ndarray], device: str) -> torch.Tensor:
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]
    out = []
    for clip in clips:
        v = torch.from_numpy(clip).permute(0, 3, 1, 2).to(device).float() / 255.0
        v = F.interpolate(v, size=(224, 224), mode="bilinear", antialias=True)
        out.append(((v - mean) / std).permute(1, 0, 2, 3))
    return torch.stack(out)  # (B, C, T, H, W)


def pool_shadow_gt(maps_thw: torch.Tensor) -> torch.Tensor:
    # (B, 16, H, W) -> (B, 1568) matching (8, 14, 14) tubelets
    return F.adaptive_avg_pool3d(maps_thw.unsqueeze(1), (8, 14, 14)).flatten(1)


def tokens_to_mean_and_time8(toks_1d: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """toks_1d: (B, 1568, 1024) -> (meanpool (B, 1024), 8-step time_readout (B, 8*1024))."""
    B, N, D = toks_1d.shape
    mean_v = toks_1d.mean(dim=1).cpu().numpy()
    t8 = toks_1d.reshape(B, 8, 196, D).mean(dim=2).reshape(B, 8 * D).cpu().numpy()
    return mean_v, t8


def fit_eval_ridge(X_tr, y_tr, X_va, y_va, X_te, y_te):
    scaler = StandardScaler()
    X_tr_s, X_va_s, X_te_s = scaler.fit_transform(X_tr), scaler.transform(X_va), scaler.transform(X_te)
    best_alpha, best_val, best_m = None, 1e9, None
    for alpha in (1.0, 10.0, 100.0, 1000.0, 10000.0, 50000.0):
        m = Ridge(alpha=alpha)
        m.fit(X_tr_s, y_tr)
        v = float(mean_absolute_error(y_va, m.predict(X_va_s)))
        if v < best_val:
            best_val, best_alpha, best_m = v, alpha, m
    preds = best_m.predict(X_te_s)
    return {
        "alpha": best_alpha,
        "test_mae": round(float(mean_absolute_error(y_te, preds)), 4),
        "test_r2": round(float(r2_score(y_te, preds)), 4),
        "model": best_m,
        "scaler": scaler,
    }


def gcs_sync(local_dir: Path, gcs_uri: str) -> bool:
    gcloud = os.environ.get("GCLOUD") or str(Path.home() / ".local" / "bin" / "gcloud")
    token_file = os.environ.get(
        "CLOUDSDK_AUTH_ACCESS_TOKEN_FILE",
        str(Path.home() / ".local" / "state" / "sparkie-bot" / "gcp" / "token"),
    )
    env = os.environ.copy()
    env["CLOUDSDK_AUTH_ACCESS_TOKEN_FILE"] = token_file
    env["CLOUDSDK_CORE_DISABLE_PROMPTS"] = "1"
    res = subprocess.run([gcloud, "storage", "rsync", "-r", str(local_dir), gcs_uri], env=env, capture_output=True)
    return res.returncode == 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shadow-steps", type=int, default=400)
    p.add_argument("--shadow-thresh", type=float, default=0.30, help="Tubelet shadow prob above which token is dropped")
    p.add_argument("--max-drop-frac", type=float, default=0.55, help="Cap dropped fraction so predictor has context")
    p.add_argument("--dynamic-dir", default="/var/tmp/jepas-assets/stanford-aimi/echonet-dynamic/unpacked/EchoNet-Dynamic")
    p.add_argument("--us-aug-dir", default="/var/tmp/jepas-assets/blender-us-aug/v1")
    p.add_argument("--output-dir", default="/home/f0rodo/training/jepas-med/med-jepa/runs/e13_shadow_drop_jepa")
    p.add_argument("--bucket", default="gavel-mrf-dev-sparkie")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gcs_uri = f"gs://{args.bucket}/med-jepa/runs/{out_dir.name}"
    https_uri = f"https://storage.googleapis.com/{args.bucket}/med-jepa/runs/{out_dir.name}"

    dyn = load_echonet_dynamic(Path(args.dynamic_dir))
    train_shadows, test_shadows = load_us_aug_split(Path(args.us_aug_dir), n_train=160)
    print(f"[e13] Shadow split: {len(train_shadows)} train / {len(test_shadows)} HELD-OUT test shadows", flush=True)

    rt_run = None
    if runtrack is not None:
        try:
            rt_client = runtrack.Client(os.environ.get("RUNTRACK_URL", "http://127.0.0.1:8765"))
            rt_run = rt_client.start(
                project="med-jepa",
                name="e13_shadow_drop_jepa",
                model="echojepa-vitl+layer0-shadownet+native-predictor",
                config=vars(args),
                datasets=["aimi-echonet-dynamic", "blender-us-aug-v1"],
            )
            print(f"[runtrack] Started run id={rt_run.id}", flush=True)
        except Exception as e:
            print(f"[runtrack] Warning: {e}", flush=True)

    # --- Stage 1: Train tiny Layer-0 ShadowNet strictly on train_shadows (0..159) ---
    rng = np.random.default_rng(42)
    shadow_net = Layer0ShadowNet().to(device)
    opt = torch.optim.AdamW(shadow_net.parameters(), lr=2e-3, weight_decay=1e-4)
    train_paths = [x[0] for x in dyn["TRAIN"]]
    t0 = time.time()

    shadow_net.train()
    for step in range(1, args.shadow_steps + 1):
        idxs = rng.integers(0, len(train_paths), size=6)
        clips, gt_maps = [], []
        for k, idx in enumerate(idxs):
            fr = decode_clip_frames(train_paths[int(idx)], num_frames=16)
            if k < 4:  # 4 occluded + 2 clean per batch so ShadowNet stays silent on clean clips!
                tu, cu = train_shadows[int(rng.integers(0, len(train_shadows)))]
                occ_fr, hm = apply_blender_occlusion_spatial(fr, tu, cu)
                clips.append(np.stack(occ_fr, axis=0))
                gt_maps.append(hm)
            else:
                clips.append(np.stack(fr, axis=0))
                gt_maps.append(np.zeros((16, 224, 224), dtype=np.float32))
        x = prep_echo_tensor(clips, device)
        gt_tok = pool_shadow_gt(torch.from_numpy(np.stack(gt_maps, axis=0)).to(device))
        gt_bin = (gt_tok > 0.25).float()

        opt.zero_grad(set_to_none=True)
        logits = shadow_net(x)
        loss = F.binary_cross_entropy_with_logits(logits, gt_bin)
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == 1:
            print(f"[ShadowNet step {step:3d}/{args.shadow_steps}] bce={loss.item():.4f} ({time.time()-t0:.1f}s)", flush=True)

    shadow_net.eval()
    torch.save(shadow_net.state_dict(), out_dir / "shadownet.pt")

    # --- Stage 2: Load Frozen EchoJEPA (ctx_enc, tgt_enc, 12-layer predictor) ---
    ctx_enc, tgt_enc, predictor = load_echojepa_with_predictor(Path.home() / ".cache" / "echojepa", device)

    # Fit clean LVEF probes on EchoNet-Dynamic TRAIN / VAL using frozen tgt_enc (both meanpool & 8-step time!)
    @torch.no_grad()
    def encode_clean(paths, batch_size=12):
        ms, ts = [], []
        for s in range(0, len(paths), batch_size):
            clips = [np.stack(decode_clip_frames(vp, 16), axis=0) for vp in paths[s : s + batch_size]]
            x = prep_echo_tensor(clips, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                toks = tgt_enc(x).float()
            mv, tv = tokens_to_mean_and_time8(toks)
            ms.append(mv)
            ts.append(tv)
        return np.concatenate(ms), np.concatenate(ts)

    print("[e13] Extracting clean EchoNet TRAIN/VAL/TEST features...", flush=True)
    Xm_tr, Xt_tr = encode_clean([x[0] for x in dyn["TRAIN"]])
    y_tr = np.array([x[1] for x in dyn["TRAIN"]], dtype=np.float32)
    Xm_va, Xt_va = encode_clean([x[0] for x in dyn["VAL"]])
    y_va = np.array([x[1] for x in dyn["VAL"]], dtype=np.float32)
    Xm_te, Xt_te = encode_clean([x[0] for x in dyn["TEST"]])
    y_te = np.array([x[1] for x in dyn["TEST"]], dtype=np.float32)

    probe_mean = fit_eval_ridge(Xm_tr, y_tr, Xm_va, y_va, Xm_te, y_te)
    probe_time = fit_eval_ridge(Xt_tr, y_tr, Xt_va, y_va, Xt_te, y_te)
    print(f"[e13] Clean EchoJEPA probe: meanpool={probe_mean['test_mae']} (R2={probe_mean['test_r2']}), "
          f"time8={probe_time['test_mae']} (R2={probe_time['test_r2']})", flush=True)

    # --- Stage 3: Evaluate ALL 4 Arms on STRICTLY HELD-OUT Test Shadows (seq_0160..0199) ---
    @torch.no_grad()
    def eval_shadow_drop_arms(test_paths):
        erng = np.random.default_rng(123)
        arms = ["frozen_baseline", "shadow_drop_only", "shadow_drop_plus_predictor", "oracle_drop_plus_predictor"]
        store_m = {a: [] for a in arms}
        store_t = {a: [] for a in arms}
        sn_aucs, sn_drop_fracs, sn_clean_fp = [], [], []

        for vp in test_paths:
            fr = decode_clip_frames(vp, 16)
            tu, cu = test_shadows[int(erng.integers(0, len(test_shadows)))]
            occ_fr, hm = apply_blender_occlusion_spatial(fr, tu, cu)

            x_occ = prep_echo_tensor([np.stack(occ_fr, axis=0)], device)
            x_cln = prep_echo_tensor([np.stack(fr, axis=0)], device)

            # ShadowNet predictions on occluded vs clean
            p_occ = torch.sigmoid(shadow_net(x_occ))[0]  # (1568,)
            p_cln = torch.sigmoid(shadow_net(x_cln))[0]
            sn_clean_fp.append(float((p_cln > args.shadow_thresh).float().mean().item()))

            gt_tok = pool_shadow_gt(torch.from_numpy(hm[None]).to(device))[0]
            gt_bin = (gt_tok > 0.25).cpu().numpy()
            if 10 < gt_bin.sum() < 1558:
                sn_aucs.append(float(roc_auc_score(gt_bin, p_occ.cpu().numpy())))

            # Helper: given per-token shadow score vector `score` (1568,), run Layer-0 Drop + optional Predictor
            def run_masked(score_vec: torch.Tensor, use_predictor: bool):
                # Select indices to drop (shadowed) vs keep (visible)
                n_drop = int((score_vec > args.shadow_thresh).sum().item())
                max_drop = int(1568 * args.max_drop_frac)
                n_drop = min(n_drop, max_drop)
                if n_drop < 8:
                    # Almost clean: pass straight through tgt_enc
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        toks = tgt_enc(x_occ).float()
                    return tokens_to_mean_and_time8(toks)

                order = torch.argsort(score_vec, descending=True)
                idx_drop = torch.sort(order[:n_drop]).values.unsqueeze(0)     # (1, n_drop)
                idx_keep = torch.sort(order[n_drop:]).values.unsqueeze(0)     # (1, n_keep)

                with torch.autocast("cuda", dtype=torch.bfloat16):
                    # Layer-0 Shadow-Drop! Shadowed patches NEVER enter Block 0!
                    z_ctx = ctx_enc(x_occ, masks=idx_keep)  # (1, n_keep, 1024)
                    if not use_predictor:
                        z_ctx_f = z_ctx.float()
                        mv = z_ctx_f.mean(dim=1).cpu().numpy()
                        # For time8 without predictor, average kept tokens per temporal slice
                        t_idx = (idx_keep[0] // 196).cpu().numpy()
                        z_np = z_ctx_f[0].cpu().numpy()
                        bins = []
                        for tb in range(8):
                            sel = z_np[t_idx == tb]
                            bins.append(sel.mean(axis=0) if len(sel) else mv[0])
                        return mv, np.concatenate(bins, axis=0)[None, :]

                    # Native Pretrained 12-Layer EchoJEPA Predictor inpaints missing heart tokens!
                    z_pred = predictor(z_ctx, masks_x=idx_keep, masks_y=idx_drop)  # (1, n_drop, 1024)
                    full = torch.zeros((1, 1568, 1024), device=device, dtype=torch.float32)
                    full.scatter_(1, idx_keep.unsqueeze(-1).expand(-1, -1, 1024), z_ctx.float())
                    full.scatter_(1, idx_drop.unsqueeze(-1).expand(-1, -1, 1024), z_pred.float())
                    return tokens_to_mean_and_time8(full)

            # (a) Frozen baseline (shadows fed straight into Layer 0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                toks_base = tgt_enc(x_occ).float()
            mv, tv = tokens_to_mean_and_time8(toks_base)
            store_m["frozen_baseline"].append(mv)
            store_t["frozen_baseline"].append(tv)

            # (b) Layer-0 Shadow-Drop only
            sn_drop_fracs.append(float((p_occ > args.shadow_thresh).float().mean().item()))
            mv, tv = run_masked(p_occ, use_predictor=False)
            store_m["shadow_drop_only"].append(mv)
            store_t["shadow_drop_only"].append(tv)

            # (c) Layer-0 Shadow-Drop + Native JEPA Predictor Inpainting
            mv, tv = run_masked(p_occ, use_predictor=True)
            store_m["shadow_drop_plus_predictor"].append(mv)
            store_t["shadow_drop_plus_predictor"].append(tv)

            # (d) Oracle Shadow-Drop + Native JEPA Predictor Inpainting (ceiling)
            mv, tv = run_masked(gt_tok, use_predictor=True)
            store_m["oracle_drop_plus_predictor"].append(mv)
            store_t["oracle_drop_plus_predictor"].append(tv)

        res = {
            "shadownet_heldout_tubelet_auroc": round(float(np.mean(sn_aucs)), 4),
            "shadownet_occ_mean_drop_frac": round(float(np.mean(sn_drop_fracs)), 4),
            "shadownet_clean_false_pos_frac": round(float(np.mean(sn_clean_fp)), 4),
            "clean_reference": {
                "meanpool_mae": probe_mean["test_mae"],
                "meanpool_r2": probe_mean["test_r2"],
                "time8_mae": probe_time["test_mae"],
                "time8_r2": probe_time["test_r2"],
            },
            "heldout_shadow_arms": {},
        }
        for a in arms:
            Xm = np.concatenate(store_m[a], axis=0)
            Xt = np.concatenate(store_t[a], axis=0)
            pm = probe_mean["model"].predict(probe_mean["scaler"].transform(Xm))
            pt = probe_time["model"].predict(probe_time["scaler"].transform(Xt))
            res["heldout_shadow_arms"][a] = {
                "meanpool_mae": round(float(mean_absolute_error(y_te, pm)), 4),
                "meanpool_r2": round(float(r2_score(y_te, pm)), 4),
                "time8_mae": round(float(mean_absolute_error(y_te, pt)), 4),
                "time8_r2": round(float(r2_score(y_te, pt)), 4),
            }
        return res

    print("[e13] Running 4-arm Layer-0 Shadow-Drop + Predictor evaluation on HELD-OUT test shadows...", flush=True)
    results = eval_shadow_drop_arms([x[0] for x in dyn["TEST"]])
    print(json.dumps(results, indent=2), flush=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    synced = gcs_sync(out_dir, gcs_uri)

    if rt_run is not None:
        m_log = {
            "shadownet_auroc": results["shadownet_heldout_tubelet_auroc"],
            "shadownet_clean_fp": results["shadownet_clean_false_pos_frac"],
            "clean_mean_mae": results["clean_reference"]["meanpool_mae"],
            "clean_time8_mae": results["clean_reference"]["time8_mae"],
        }
        for a, vals in results["heldout_shadow_arms"].items():
            m_log[f"{a}_mean_mae"] = vals["meanpool_mae"]
            m_log[f"{a}_time8_mae"] = vals["time8_mae"]
        rt_run.log(1, metrics=m_log)
        rt_run.finish(status="completed", links={"gcs_results": https_uri} if synced else {})
    print(f"[DONE] E13 results saved to {out_dir / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
