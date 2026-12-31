#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "av>=14.0.0",
#   "numpy>=2.0.0",
#   "openpyxl>=3.1.0",
#   "pillow>=11.0.0",
#   "scikit-learn>=1.6.0",
#   "torch>=2.6.0",
#   "transformers>=4.49.0",
# ]
# ///
"""E9 & E10a Video JEPA / Video-MAE trainer + automatic meanpool evaluation gate.

Supports all pre-registered E9 & E10a arms from docs/e9-e11-video-occlusion-programme.md:
  Arms (--arm):
    - video_mae         : Spatio-temporal tube masking + pixel patch reconstruction (mandatory control)
    - video_lejepa      : Spatio-temporal tube prediction + SIGReg covariance/variance regularization
    - video_jepa_pixels : EMA-target latent JEPA + lightweight auxiliary pixel decoder

  Augmentation (--aug):
    - none              : Clean clinical echo video (E9)
    - cutout            : Random rectangular cutout (E10a dumb-masking control)
    - blender           : Paired Blender ultrasound acoustic shadow + dropout (E10a: occluded -> clean target)

Permanent E6-E8 guardrails enforced:
  - Strictly plain `meanpool` readout for all downstream probes (NO untouched pooling heads).
  - Logs pred_loss, token_cosine_to_init, and fp32 effective rank (`rank_residual`) to Runtrack.
  - Evaluates EchoNet-Dynamic (100%, 5% x 3 seeds, 1% x 3 seeds), Blender-occluded EchoNet-Dynamic TEST,
    held-out EchoNet-Pediatric A4C, and held-out EchoNet-TEE-View, then syncs results/logs to GCS.
"""

import argparse
import copy
import csv
import json
import math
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
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from transformers import AutoImageProcessor, AutoModel

RUNTRACK_DIR = Path.home() / "Development" / "runtrack"
if RUNTRACK_DIR.exists():
    sys.path.insert(0, str(RUNTRACK_DIR))
try:
    import runtrack
except ImportError:
    runtrack = None


# ---------------------------------------------------------------------------
# Video & Blender Occlusion Utilities
# ---------------------------------------------------------------------------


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


def apply_blender_occlusion(
    frames: list[np.ndarray], trans_u8: np.ndarray, clutter_u8: np.ndarray
) -> list[np.ndarray]:
    out = []
    T = min(len(frames), trans_u8.shape[0])
    for i in range(len(frames)):
        f = frames[i].astype(np.float32) / 255.0
        h, w = f.shape[:2]
        ti = i % T
        t_img = Image.fromarray(trans_u8[ti], mode="L").resize((w, h), resample=Image.BILINEAR)
        c_img = Image.fromarray(clutter_u8[ti], mode="L").resize((w, h), resample=Image.BILINEAR)
        trans = np.asarray(t_img, dtype=np.float32)[..., None] / 255.0
        clut = np.asarray(c_img, dtype=np.float32)[..., None] / 255.0
        occ = np.clip(f * trans + clut, 0.0, 1.0)
        out.append((occ * 255.0).astype(np.uint8))
    return out


def apply_random_cutout(frames: list[np.ndarray], rng: np.random.Generator) -> list[np.ndarray]:
    """E10a control: random rectangular cutout covering 20-40% of frame area (temporally consistent)."""
    h, w = frames[0].shape[:2]
    area_frac = float(rng.uniform(0.20, 0.40))
    ch = int(h * math.sqrt(area_frac))
    cw = int(w * math.sqrt(area_frac))
    y0 = int(rng.integers(0, max(1, h - ch)))
    x0 = int(rng.integers(0, max(1, w - cw)))
    out = []
    for f in frames:
        fc = f.copy()
        fc[y0 : y0 + ch, x0 : x0 + cw] = 0
        out.append(fc)
    return out


def load_us_aug_bank(aug_dir: Path | None) -> list[tuple[np.ndarray, np.ndarray]]:
    if aug_dir is None or not aug_dir.exists():
        return []
    bank = []
    for seq in sorted(aug_dir.glob("seq_*")):
        tp, cp = seq / "transmission.npy", seq / "clutter.npy"
        if tp.exists() and cp.exists():
            bank.append((np.load(tp), np.load(cp)))
    return bank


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


def load_echonet_pediatric_a4c(root: Path):
    rows = {"TRAIN": [], "VAL": [], "TEST": []}
    with open(root / "FileList.csv") as fh:
        for r in csv.DictReader(fh):
            fold = int(r["Split"])
            sp = "TEST" if fold == 9 else ("VAL" if fold == 8 else "TRAIN")
            fn = r["FileName"].strip()
            vp = root / "Videos" / (fn if fn.endswith(".avi") else f"{fn}.avi")
            if vp.exists():
                rows[sp].append((vp, float(r["EF"])))
    return rows


def load_tee_view(root: Path, min_per_class: int = 10):
    """Load EchoNet-TEE-View clips and true `Standard Imaging Plane` labels from manifest.xlsx."""
    import openpyxl
    from collections import Counter

    raw_items = []
    for sub in sorted(root.iterdir()):
        mf = sub / "manifest.xlsx"
        if not (sub.is_dir() and mf.exists()):
            continue
        avis = sorted(sub.glob("*.avi"))
        wb = openpyxl.load_workbook(mf, read_only=True)
        ws = wb.active
        rows = list(ws.iter_rows(values_only=True))
        wb.close()
        if len(rows) < 2:
            continue
        header = [str(c).strip() if c is not None else "" for c in rows[0]]
        col_idx = header.index("Standard Imaging Plane") if "Standard Imaging Plane" in header else 1
        data_rows = rows[1:]
        for vp, row in zip(avis, data_rows):
            lbl = str(row[col_idx]).strip() if col_idx < len(row) and row[col_idx] is not None else ""
            if lbl and lbl.lower() != "other":
                raw_items.append((vp, lbl))
    counts = Counter(lbl for _, lbl in raw_items)
    keep = sorted(k for k, c in counts.items() if c >= min_per_class)
    lbl2id = {k: i for i, k in enumerate(keep)}
    paths = [vp for vp, lbl in raw_items if lbl in lbl2id]
    labels = np.array([lbl2id[lbl] for _, lbl in raw_items if lbl in lbl2id], dtype=np.int64)
    return paths, labels


# ---------------------------------------------------------------------------
# Spatio-Temporal Video JEPA / MAE Model
# ---------------------------------------------------------------------------


class SpatioTemporalVideoEncoder(nn.Module):
    """Wraps a pretrained ViT backbone (DINOv2 or MedSigLIP) with spatial down-pooling
    to an 8x8 grid per frame + a 2-layer temporal Transformer over (T, 64) tokens."""

    def __init__(self, model_id: str, unfreeze_blocks: int = 4, num_frames: int = 16, grid_size: int = 8):
        super().__init__()
        self.model_id = model_id
        self.num_frames = num_frames
        self.grid_size = grid_size
        base = AutoModel.from_pretrained(model_id, torch_dtype=torch.float32)
        self.is_siglip = hasattr(base, "vision_model")
        self.backbone = base.vision_model if self.is_siglip else base
        self.dim = self.backbone.config.hidden_size

        # Freeze all backbone params, then unfreeze last `unfreeze_blocks` encoder layers
        for p in self.backbone.parameters():
            p.requires_grad = False
        layers = self.backbone.encoder.layers if self.is_siglip else self.backbone.encoder.layer
        for blk in layers[-unfreeze_blocks:]:
            for p in blk.parameters():
                p.requires_grad = True

        # Temporal positional embedding + 2-layer temporal Transformer
        self.time_pos = nn.Parameter(torch.randn(1, num_frames, 1, self.dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.dim, nhead=8, dim_feedforward=self.dim * 2,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.temporal_enc = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.temporal_scale = nn.Parameter(torch.tensor(0.1))
        self.out_norm = nn.LayerNorm(self.dim)

    def forward_tokens(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """pixel_values: (B, T, C, H, W) -> returns (B, T, G*G, D) spatio-temporal tokens."""
        B, T, C, H, W = pixel_values.shape
        flat = pixel_values.reshape(B * T, C, H, W)
        out = self.backbone(pixel_values=flat).last_hidden_state
        if not self.is_siglip:
            out = out[:, 1:, :]  # drop CLS
        N = out.shape[1]
        S = int(round(math.sqrt(N)))
        # Pool spatial grid SxS -> GxG (8x8 = 64 tokens/frame)
        grid = out.transpose(1, 2).reshape(B * T, self.dim, S, S)
        pooled = F.adaptive_avg_pool2d(grid, (self.grid_size, self.grid_size))
        tokens = pooled.flatten(2).transpose(1, 2).reshape(B, T, self.grid_size * self.grid_size, self.dim)

        # Apply temporal Transformer per spatial location (B*G*G, T, D)
        tokens = tokens + self.time_pos[:, :T]
        G2 = self.grid_size * self.grid_size
        t_in = tokens.permute(0, 2, 1, 3).reshape(B * G2, T, self.dim)
        t_out = t_in + self.temporal_scale * self.temporal_enc(t_in)
        t_out = t_out.reshape(B, G2, T, self.dim).permute(0, 2, 1, 3)
        return self.out_norm(t_out)

    @torch.no_grad()
    def encode_meanpool(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Strictly plain meanpool over all spatial & temporal tokens (NO untouched pooling head)."""
        toks = self.forward_tokens(pixel_values)  # (B, T, G*G, D)
        return toks.mean(dim=(1, 2))


class TubePredictor(nn.Module):
    """Lightweight MLP/Transformer predictor for masked spatio-temporal tubes."""

    def __init__(self, dim: int):
        super().__init__()
        self.mask_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=8, dim_feedforward=dim * 2,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.net = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Linear(dim, dim)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """tokens: (B, T, G2, D), mask: (B, T, G2) bool (True = masked)."""
        B, T, G2, D = tokens.shape
        x = tokens.reshape(B, T * G2, D)
        m = mask.reshape(B, T * G2, 1)
        x_in = torch.where(m, self.mask_token.expand_as(x), x)
        return self.head(self.net(x_in)).reshape(B, T, G2, D)


def sample_tube_mask(B: int, T: int, G: int, mask_ratio: float = 0.60, device="cuda") -> torch.Tensor:
    """Samples temporally contiguous spatio-temporal tubes (4-8 consecutive frames)."""
    mask = torch.zeros((B, T, G, G), dtype=torch.bool, device=device)
    for b in range(B):
        target_cells = int(round(T * G * G * mask_ratio))
        covered = 0
        attempts = 0
        while covered < target_cells and attempts < 40:
            attempts += 1
            t_len = int(torch.randint(4, min(9, T + 1), (1,)).item())
            t0 = int(torch.randint(0, max(1, T - t_len + 1), (1,)).item())
            bh = int(torch.randint(2, max(3, G // 2 + 1), (1,)).item())
            bw = int(torch.randint(2, max(3, G // 2 + 1), (1,)).item())
            y0 = int(torch.randint(0, G - bh + 1, (1,)).item())
            x0 = int(torch.randint(0, G - bw + 1, (1,)).item())
            mask[b, t0 : t0 + t_len, y0 : y0 + bh, x0 : x0 + bw] = True
            covered = int(mask[b].sum().item())
    return mask.reshape(B, T, G * G)


def sigreg_loss(z: torch.Tensor) -> torch.Tensor:
    """LeJEPA-style isotropic variance + off-diagonal covariance regularizer in fp32."""
    zf = z.float().reshape(-1, z.shape[-1])
    zf = zf - zf.mean(dim=0, keepdim=True)
    std = torch.sqrt(zf.var(dim=0) + 1e-4)
    var_term = F.relu(1.0 - std).mean()
    cov = (zf.T @ zf) / max(zf.shape[0] - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_term = (off_diag ** 2).mean()
    return var_term + cov_term


@torch.no_grad()
def effective_rank_fp32(z: torch.Tensor) -> float:
    """Entropy-based effective rank in fp32 (guards against representation collapse)."""
    zf = z.float().reshape(-1, z.shape[-1])
    zf = zf - zf.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(zf)
    p = (s ** 2) / (s ** 2).sum().clamp_min(1e-12)
    ent = -(p * p.clamp_min(1e-12).log()).sum()
    return float(ent.exp().item())


# ---------------------------------------------------------------------------
# Evaluation Gate & GCS Sync
# ---------------------------------------------------------------------------


def fit_eval_ridge(X_tr, y_tr, X_va, y_va, X_te, y_te):
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)
    X_te_s = scaler.transform(X_te)
    best_alpha, best_val, best_m = None, 1e9, None
    for alpha in (1.0, 10.0, 100.0, 1000.0, 10000.0):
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


def gcs_sync(local_dir: Path, gcs_uri: str):
    gcloud = os.environ.get("GCLOUD") or str(Path.home() / ".local" / "bin" / "gcloud")
    token_file = os.environ.get(
        "CLOUDSDK_AUTH_ACCESS_TOKEN_FILE",
        str(Path.home() / ".local" / "state" / "sparkie-bot" / "gcp" / "token"),
    )
    env = os.environ.copy()
    env["CLOUDSDK_AUTH_ACCESS_TOKEN_FILE"] = token_file
    env["CLOUDSDK_CORE_DISABLE_PROMPTS"] = "1"
    cmd = [gcloud, "storage", "rsync", "-r", str(local_dir), gcs_uri]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"[gcs] WARNING rsync failed: {res.stderr.strip()}", flush=True)
    else:
        print(f"[gcs] Synced {local_dir} -> {gcs_uri}", flush=True)


def preprocess_clip(processor, frames: list[np.ndarray]) -> torch.Tensor:
    imgs = [Image.fromarray(x).convert("RGB") for x in frames]
    return processor(images=imgs, return_tensors="pt")["pixel_values"]  # (T, C, H, W)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=["video_mae", "video_lejepa", "video_jepa_pixels"], required=True)
    p.add_argument("--aug", choices=["none", "cutout", "blender"], default="none")
    p.add_argument("--model-id", default="facebook/dinov2-base")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--unfreeze", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--dynamic-dir", default="/var/tmp/jepas-assets/stanford-aimi/echonet-dynamic/unpacked/EchoNet-Dynamic")
    p.add_argument("--pediatric-dir", default="/var/tmp/jepas-assets/stanford-aimi/echonet-pediatric/raw/pediatric_echo_avi/A4C")
    p.add_argument("--tee-dir", default="/var/tmp/jepas-assets/stanford-aimi/echonet-tee-view/raw")
    p.add_argument("--us-aug-dir", default="/var/tmp/jepas-assets/blender-us-aug/v1")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--bucket", default="gavel-mrf-dev-sparkie")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gcs_uri = f"gs://{args.bucket}/med-jepa/runs/{out_dir.name}"

    dyn = load_echonet_dynamic(Path(args.dynamic_dir))
    aug_bank = load_us_aug_bank(Path(args.us_aug_dir))
    if args.aug == "blender" and not aug_bank:
        raise RuntimeError(f"--aug blender requested but no overlays found in {args.us_aug_dir}")

    processor = AutoImageProcessor.from_pretrained(args.model_id)
    student = SpatioTemporalVideoEncoder(args.model_id, unfreeze_blocks=args.unfreeze, num_frames=args.frames).to(device)
    init_ref = copy.deepcopy(student).eval()
    for p_ref in init_ref.parameters():
        p_ref.requires_grad = False

    teacher = copy.deepcopy(student).eval() if args.arm == "video_jepa_pixels" else None
    if teacher is not None:
        for p_t in teacher.parameters():
            p_t.requires_grad = False

    predictor = TubePredictor(student.dim).to(device)
    pix_dec = nn.Linear(student.dim, 3 * 8 * 8).to(device) if args.arm in ("video_mae", "video_jepa_pixels") else None

    params = [p for p in student.parameters() if p.requires_grad] + list(predictor.parameters())
    if pix_dec is not None:
        params += list(pix_dec.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.steps, 1))

    rt_run = None
    if runtrack is not None:
        try:
            rt_client = runtrack.Client("http://127.0.0.1:8765")
            rt_run = rt_client.start(
                project="med-jepa",
                name=out_dir.name,
                model=f"{args.model_id.split('/')[-1]}-{args.arm}-{args.aug}",
                config=vars(args),
                datasets=["aimi-echonet-dynamic", "aimi-echonet-pediatric", "aimi-echonet-tee-view"],
            )
            print(f"[runtrack] Started run id={rt_run.id}", flush=True)
        except Exception as e:
            print(f"[runtrack] Warning: {e}", flush=True)

    train_paths = [x[0] for x in dyn["TRAIN"]]
    t0 = time.time()
    history = []

    for step in range(1, args.steps + 1):
        idxs = rng.integers(0, len(train_paths), size=args.batch_size)
        clean_clips, ctx_clips = [], []
        for idx in idxs:
            frames = decode_clip_frames(train_paths[int(idx)], num_frames=args.frames)
            clean_t = preprocess_clip(processor, frames)
            if args.aug == "blender":
                t_u8, c_u8 = aug_bank[int(rng.integers(0, len(aug_bank)))]
                occ_frames = apply_blender_occlusion(frames, t_u8, c_u8)
                ctx_t = preprocess_clip(processor, occ_frames)
            elif args.aug == "cutout":
                ctx_t = preprocess_clip(processor, apply_random_cutout(frames, rng))
            else:
                ctx_t = clean_t
            clean_clips.append(clean_t)
            ctx_clips.append(ctx_t)

        x_clean = torch.stack(clean_clips, dim=0).to(device)  # (B, T, C, H, W)
        x_ctx = torch.stack(ctx_clips, dim=0).to(device)
        B, T = x_ctx.shape[:2]
        mask = sample_tube_mask(B, T, student.grid_size, mask_ratio=0.60, device=device)

        # Downsampled RGB patch targets for MAE / pixel decoder: (B, T, G*G, 3*8*8)
        pix_target = None
        if pix_dec is not None:
            G = student.grid_size
            img_small = F.interpolate(x_clean.reshape(B * T, 3, x_clean.shape[3], x_clean.shape[4]), size=(G * 8, G * 8), mode="bilinear", align_corners=False)
            pix_target = img_small.unfold(2, 8, 8).unfold(3, 8, 8).permute(0, 2, 3, 1, 4, 5).reshape(B, T, G * G, 3 * 8 * 8)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            z_ctx = student.forward_tokens(x_ctx)
            pred = predictor(z_ctx, mask)

            if args.arm == "video_mae":
                pix_pred = pix_dec(pred)
                loss_pred = F.mse_loss(pix_pred[mask], pix_target[mask])
                loss = loss_pred
            elif args.arm == "video_lejepa":
                with torch.no_grad():
                    z_tgt = student.forward_tokens(x_clean).detach()
                loss_pred = F.mse_loss(F.layer_norm(pred[mask], (student.dim,)), F.layer_norm(z_tgt[mask], (student.dim,)))
                loss_reg = sigreg_loss(z_ctx)
                loss = loss_pred + 0.1 * loss_reg
            else:  # video_jepa_pixels
                with torch.no_grad():
                    z_tgt = teacher.forward_tokens(x_clean)
                loss_pred = F.mse_loss(F.layer_norm(pred[mask], (student.dim,)), F.layer_norm(z_tgt[mask], (student.dim,)))
                loss_pix = F.mse_loss(pix_dec(pred)[mask], pix_target[mask])
                loss = loss_pred + 0.25 * loss_pix

        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()

        # EMA update for teacher
        if teacher is not None:
            ema = 0.996
            with torch.no_grad():
                for ps, pt in zip(student.parameters(), teacher.parameters()):
                    pt.data.mul_(ema).add_(ps.data, alpha=1.0 - ema)

        if step % 100 == 0 or step == 1 or step == args.steps:
            with torch.no_grad():
                z_init = init_ref.forward_tokens(x_clean)
                cos_init = float(F.cosine_similarity(z_ctx.float(), z_init.float(), dim=-1).mean().item())
                erank = effective_rank_fp32(z_ctx)
            rec = {
                "step": step,
                "loss": round(float(loss.item()), 5),
                "pred_loss": round(float(loss_pred.item()), 5),
                "cos_to_init": round(cos_init, 5),
                "rank_residual": round(erank, 2),
                "elapsed_s": round(time.time() - t0, 1),
            }
            history.append(rec)
            print(f"[step {step:4d}/{args.steps}] {rec}", flush=True)
            if rt_run is not None:
                rt_run.log(step, metrics={k: float(v) for k, v in rec.items() if k != "step"})

    ckpt_path = out_dir / f"student_seed{args.seed}.pt"
    torch.save({"student": student.state_dict(), "args": vars(args)}, ckpt_path)

    eval_summary = {}
    if not args.skip_eval:
        student.eval()
        print("\n=== Running E9/E10a Meanpool Gate ===", flush=True)

        @torch.no_grad()
        def encode_list(paths, apply_occ=False):
            erng = np.random.default_rng(99)
            vecs = []
            for vp in paths:
                fr = decode_clip_frames(vp, num_frames=args.frames)
                if apply_occ and aug_bank:
                    tu, cu = aug_bank[int(erng.integers(0, len(aug_bank)))]
                    fr = apply_blender_occlusion(fr, tu, cu)
                x = preprocess_clip(processor, fr).unsqueeze(0).to(device)
                with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                    v = student.encode_meanpool(x)[0].float().cpu().numpy()
                vecs.append(v)
            return np.stack(vecs, axis=0)

        X_tr = encode_list([x[0] for x in dyn["TRAIN"]])
        y_tr = np.array([x[1] for x in dyn["TRAIN"]], dtype=np.float32)
        X_va = encode_list([x[0] for x in dyn["VAL"]])
        y_va = np.array([x[1] for x in dyn["VAL"]], dtype=np.float32)
        X_te = encode_list([x[0] for x in dyn["TEST"]])
        y_te = np.array([x[1] for x in dyn["TEST"]], dtype=np.float32)

        r100 = fit_eval_ridge(X_tr, y_tr, X_va, y_va, X_te, y_te)
        low_label = {}
        for fn_name, frac in (("5pct", 0.05), ("1pct", 0.01)):
            maes = []
            n_sub = max(20, int(round(len(X_tr) * frac)))
            for s in (0, 1, 2):
                idx = np.random.default_rng(s).choice(len(X_tr), size=n_sub, replace=False)
                maes.append(fit_eval_ridge(X_tr[idx], y_tr[idx], X_va, y_va, X_te, y_te)["test_mae"])
            low_label[fn_name] = {"mae_mean": round(float(np.mean(maes)), 4), "mae_sd": round(float(np.std(maes)), 4)}

        occ_res = None
        if aug_bank:
            X_te_occ = encode_list([x[0] for x in dyn["TEST"]], apply_occ=True)
            p_occ = r100["model"].predict(r100["scaler"].transform(X_te_occ))
            occ_mae = float(mean_absolute_error(y_te, p_occ))
            occ_res = {"test_mae": round(occ_mae, 4), "mae_degradation": round(occ_mae - r100["test_mae"], 4)}

        ped = load_echonet_pediatric_a4c(Path(args.pediatric_dir))
        r_ped = fit_eval_ridge(
            encode_list([x[0] for x in ped["TRAIN"]]), np.array([x[1] for x in ped["TRAIN"]], dtype=np.float32),
            encode_list([x[0] for x in ped["VAL"]]), np.array([x[1] for x in ped["VAL"]], dtype=np.float32),
            encode_list([x[0] for x in ped["TEST"]]), np.array([x[1] for x in ped["TEST"]], dtype=np.float32),
        )

        tee_paths, tee_y = load_tee_view(Path(args.tee_dir))
        Xt = encode_list(tee_paths)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        tee_accs = []
        for tr_i, te_i in skf.split(Xt, tee_y):
            sc = StandardScaler()
            clf = LogisticRegression(max_iter=1000, C=1.0)
            clf.fit(sc.fit_transform(Xt[tr_i]), tee_y[tr_i])
            tee_accs.append(float(balanced_accuracy_score(tee_y[te_i], clf.predict(sc.transform(Xt[te_i])))))

        eval_summary = {
            "echonet_dynamic_100pct": {"test_mae": r100["test_mae"], "test_r2": r100["test_r2"]},
            "echonet_dynamic_low_label": low_label,
            "echonet_dynamic_blender_occluded": occ_res,
            "echonet_pediatric_a4c": {"test_mae": r_ped["test_mae"], "test_r2": r_ped["test_r2"]},
            "echonet_tee_view_5fold": {"balanced_acc_mean": round(float(np.mean(tee_accs)), 4), "balanced_acc_sd": round(float(np.std(tee_accs)), 4)},
        }

    out_payload = {"args": vars(args), "history": history, "eval": eval_summary}
    (out_dir / "results.json").write_text(json.dumps(out_payload, indent=2))
    gcs_sync(out_dir, gcs_uri)
    https_uri = f"https://storage.googleapis.com/{args.bucket}/med-jepa/runs/{out_dir.name}"
    if rt_run is not None:
        rt_run.finish(status="completed", links={"gcs_results": https_uri})
    print(f"[DONE] Saved {out_dir / 'results.json'} and synced to {gcs_uri}", flush=True)


if __name__ == "__main__":
    main()
