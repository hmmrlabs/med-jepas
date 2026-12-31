#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "av>=14.0.0",
#   "einops",
#   "gdown",
#   "numpy>=2.0.0",
#   "openpyxl>=3.1.0",
#   "pillow>=11.0.0",
#   "scikit-learn>=1.6.0",
#   "timm",
#   "torch>=2.6.0",
#   "torchvision>=0.21.0",
#   "transformers>=4.52.0",
# ]
# ///
"""E12a: PhysJEPA — Factorized Physics-Appearance-Memory Clinical World Model.

Implements the architecture proposed in docs/e12-novel-phantom-jepa-arch.md to directly address
all four empirical weaknesses measured across E6-E10:
  1. Orthogonal latent factorization: splits backbone tokens h -> (z_phys, z_app)
     enforced by cross-covariance penalty ||Cov(z_phys, z_app)||_F^2 -> 0.
  2. Asymmetric occlusion-consistent physics target:
     z_phys(Blender-occluded) -> z_phys_teacher(clean) + clean anchor + SIGReg(z_phys).
  3. Explicit nuisance routing into z_app:
     z_app(occluded) predicts the appearance/occlusion residual (h_init(occ) - h_init(clean)),
     explicitly draining acoustic shadow & probe-texture variance out of z_phys.
  4. Residual temporal occlusion-memory refinement (M_t) on z_phys:
     lightweight residual self-attention across tokens (init scale=0.1) so occluded frames
     borrow cardiac kinematics from neighboring unoccluded frames.
  5. Parameter-free meanpool(z_phys) downstream readout + quantitative disentanglement audit
     (probing both z_phys and z_app on LVEF & occlusion detection).
"""

import argparse
import copy
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import av
import numpy as np
import openpyxl
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoVideoProcessor

RUNTRACK_DIR = Path.home() / "Development" / "runtrack"
if RUNTRACK_DIR.exists():
    sys.path.insert(0, str(RUNTRACK_DIR))
try:
    import runtrack
except ImportError:
    runtrack = None


# ---------------------------------------------------------------------------
# Data & Blender Occlusion Helpers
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


def load_us_aug_bank(aug_dir: Path) -> list[tuple[np.ndarray, np.ndarray]]:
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
        for vp, row in zip(avis, rows[1:]):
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
# PhysJEPA Model & Losses
# ---------------------------------------------------------------------------


ECHO = "bowang-lab/echojepa-vitl-mimic"
ECHO_CODE = "77208e1a8521c0e82f79579eebe4b22f46c5ccbd"
ECHO_FILE_ID = "1T_ubAMpDMEByH7V6TJu9iT5Yf9IxlDBB"
ECHO_SHA256 = "c1f43dfb2bac17a8fa15aabee2558e936e3f7e631c33ed369c15f90688adc3e0"


def load_echojepa(work: Path):
    import gdown

    work.mkdir(parents=True, exist_ok=True)
    repo, ck = work / "EchoJEPA", work / "echojepa-vitl.pt"
    if not repo.exists():
        subprocess.run(["git", "clone", "-q", "https://github.com/bowang-lab/EchoJEPA", str(repo)], check=True)
        subprocess.run(["git", "-C", str(repo), "checkout", "-q", ECHO_CODE], check=True)
    if not ck.exists():
        gdown.download(id=ECHO_FILE_ID, output=str(ck), quiet=True)
    with open(ck, "rb") as fh:
        digest = hashlib.file_digest(fh, "sha256").hexdigest()
    if digest != ECHO_SHA256:
        raise RuntimeError(f"EchoJEPA checkpoint sha256 mismatch: {digest}")
    sys.path.append(str(repo))
    from src.models import vision_transformer as vit

    state = torch.load(ck, map_location="cpu", weights_only=True, mmap=True)["target_encoder"]
    state = {k.replace("module.", "").replace("backbone.", ""): v for k, v in state.items()}
    model = vit.vit_large(
        img_size=224, num_frames=16, patch_size=16, tubelet_size=2, uniform_power=True, use_rope=True
    )
    model.load_state_dict(state, strict=True)
    return model


def load_encoder(model_id: str, device: str):
    if model_id == ECHO:
        model = load_echojepa(Path.home() / ".cache" / "echojepa").to(device)
        mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
        std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]

        def prep(clips):
            out = []
            for clip in clips:
                v = torch.from_numpy(clip).permute(0, 3, 1, 2).to(device).float() / 255.0
                v = F.interpolate(v, size=(224, 224), mode="bilinear", antialias=True)
                out.append(((v - mean) / std).permute(1, 0, 2, 3))
            return torch.stack(out)

        return model, prep

    processor = AutoVideoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id, dtype=torch.bfloat16).to(device)

    def prep(clips):
        px = processor(clips, return_tensors="pt")["pixel_values_videos"]
        return px.to(device, dtype=torch.bfloat16)

    return model, prep


def get_encoder_layers(model):
    if hasattr(model, "blocks"):
        return model.blocks
    for path in (("encoder", "layer"), ("encoder", "layers"), ("vision_model", "encoder", "layers")):
        cur = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok:
            return cur
    raise RuntimeError(f"Could not locate transformer layers on {type(model).__name__}")


def forward_video_tokens(model, pixel_values_videos: torch.Tensor) -> torch.Tensor:
    if hasattr(model, "blocks"):
        with torch.autocast(pixel_values_videos.device.type, dtype=torch.bfloat16):
            return model(pixel_values_videos)
    if hasattr(model, "get_vision_features"):
        out = model.get_vision_features(pixel_values_videos=pixel_values_videos)
        return out.last_hidden_state if hasattr(out, "last_hidden_state") else out
    return model(pixel_values_videos=pixel_values_videos).last_hidden_state


class PhysJEPAWrapper(nn.Module):
    """Wraps a video JEPA backbone with:
      - Residual physics subspace projection: z_phys = h + scale_p * MLP_phys(h)  (dim D)
      - Orthogonal appearance/nuisance head:  z_app  = MLP_app(h)               (dim D_app)
      - Residual occlusion-memory refinement over z_phys tokens (dim D, init scale=0.1)
      - Appearance-residual decoder predicting (h_init(occ) - h_init(clean)) from z_app
    """

    def __init__(self, backbone: nn.Module, dim: int, app_dim: int = 256):
        super().__init__()
        self.backbone = backbone
        self.dim = dim
        self.app_dim = app_dim

        # Residual physics adapter (initialized near identity so clean geometry is preserved at step 0)
        self.phys_mlp = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.phys_scale = nn.Parameter(torch.tensor(0.1))

        # Lightweight residual occlusion-memory cross-token refinement on z_phys (4-head self-attention)
        mem_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=8, dim_feedforward=dim * 2,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.occ_memory = nn.TransformerEncoder(mem_layer, num_layers=1)
        self.mem_scale = nn.Parameter(torch.tensor(0.05))

        # Separate nuisance appearance / occlusion subspace z_app
        self.app_proj = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, app_dim),
            nn.GELU(),
            nn.Linear(app_dim, app_dim),
        )
        # Predicts the occlusion/appearance shift (h_init(occ) - h_init(clean)) strictly from z_app
        self.app_res_head = nn.Linear(app_dim, dim)

    def forward(self, pixel_values_videos: torch.Tensor):
        h = forward_video_tokens(self.backbone, pixel_values_videos)  # (B, N, D)
        h_f = h.float()
        # Physics branch: residual refinement + occlusion-memory context borrowing
        z_phys = h_f + self.phys_scale * self.phys_mlp(h_f)
        # Downsample tokens by 4x strided pooling for fast global occlusion-memory broadcast
        B, N, D = z_phys.shape
        if N > 256:
            stride = max(1, N // 256)
            mem_ctx = self.occ_memory(z_phys[:, ::stride, :])  # (B, ~256, D)
            # Interpolate memory summary back to all tokens
            mem_up = F.interpolate(mem_ctx.transpose(1, 2), size=N, mode="linear", align_corners=False).transpose(1, 2)
            z_phys = z_phys + self.mem_scale * mem_up
        else:
            z_phys = z_phys + self.mem_scale * self.occ_memory(z_phys)

        z_app = self.app_proj(h_f)
        return z_phys, z_app


def sigreg_loss(z: torch.Tensor) -> torch.Tensor:
    zf = z.float().reshape(-1, z.shape[-1])
    zf = zf - zf.mean(dim=0, keepdim=True)
    std = torch.sqrt(zf.var(dim=0) + 1e-4)
    var_term = F.relu(1.0 - std).mean()
    cov = (zf.T @ zf) / max(zf.shape[0] - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    return var_term + (off_diag ** 2).mean()


def cross_cov_orthogonality_loss(z_phys: torch.Tensor, z_app: torch.Tensor) -> torch.Tensor:
    """Enforces ||Cov(z_phys, z_app)||_F^2 -> 0 so nuisance appearance stays orthogonal to z_phys."""
    zp = z_phys.float().reshape(-1, z_phys.shape[-1])
    za = z_app.float().reshape(-1, z_app.shape[-1])
    zp = (zp - zp.mean(dim=0, keepdim=True)) / (zp.std(dim=0, keepdim=True) + 1e-4)
    za = (za - za.mean(dim=0, keepdim=True)) / (za.std(dim=0, keepdim=True) + 1e-4)
    cc = (zp.T @ za) / max(zp.shape[0] - 1, 1)
    return (cc ** 2).mean()


@torch.no_grad()
def effective_rank_fp32(z: torch.Tensor) -> float:
    zf = z.float().reshape(-1, z.shape[-1])
    zf = zf - zf.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(zf)
    p = (s ** 2) / (s ** 2).sum().clamp_min(1e-12)
    return float((-(p * p.clamp_min(1e-12).log()).sum()).exp().item())


def fit_eval_ridge(X_tr, y_tr, X_va, y_va, X_te, y_te):
    scaler = StandardScaler()
    X_tr_s, X_va_s, X_te_s = scaler.fit_transform(X_tr), scaler.transform(X_va), scaler.transform(X_te)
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
    subprocess.run([gcloud, "storage", "rsync", "-r", str(local_dir), gcs_uri], env=env, capture_output=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", default="bowang-lab/echojepa-vitl-mimic")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--unfreeze", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--head-lr", type=float, default=3e-4)
    p.add_argument("--anchor-w", type=float, default=0.5)
    p.add_argument("--orth-w", type=float, default=0.5)
    p.add_argument("--app-w", type=float, default=0.25)
    p.add_argument("--sigreg-w", type=float, default=0.05)
    p.add_argument("--dynamic-dir", default="/var/tmp/jepas-assets/stanford-aimi/echonet-dynamic/unpacked/EchoNet-Dynamic")
    p.add_argument("--pediatric-dir", default="/var/tmp/jepas-assets/stanford-aimi/echonet-pediatric/raw/pediatric_echo_avi/A4C")
    p.add_argument("--tee-dir", default="/var/tmp/jepas-assets/stanford-aimi/echonet-tee-view/raw")
    p.add_argument("--us-aug-dir", default="/var/tmp/jepas-assets/blender-us-aug/v1")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--bucket", default="gavel-mrf-dev-sparkie")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gcs_uri = f"gs://{args.bucket}/med-jepa/runs/{out_dir.name}"
    https_uri = f"https://storage.googleapis.com/{args.bucket}/med-jepa/runs/{out_dir.name}"

    dyn = load_echonet_dynamic(Path(args.dynamic_dir))
    aug_bank = load_us_aug_bank(Path(args.us_aug_dir))
    assert aug_bank, f"No Blender US overlays found in {args.us_aug_dir}"

    backbone, prep_batch = load_encoder(args.model_id, device)
    teacher = copy.deepcopy(backbone).eval()
    for pt in teacher.parameters():
        pt.requires_grad = False

    for ps in backbone.parameters():
        ps.requires_grad = False
    for blk in get_encoder_layers(backbone)[-args.unfreeze:]:
        for ps in blk.parameters():
            ps.requires_grad = True

    dim = getattr(backbone, "embed_dim", None) or backbone.config.hidden_size
    model = PhysJEPAWrapper(backbone, dim=dim, app_dim=256).to(device)

    backbone_params = [ps for ps in model.backbone.parameters() if ps.requires_grad]
    head_params = [
        ps for n, ps in model.named_parameters() if ps.requires_grad and not n.startswith("backbone.")
    ]
    opt = torch.optim.AdamW(
        [{"params": backbone_params, "lr": args.lr}, {"params": head_params, "lr": args.head_lr}],
        weight_decay=0.05,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.steps, 1))

    rt_run = None
    if runtrack is not None:
        try:
            rt_client = runtrack.Client("http://127.0.0.1:8765")
            rt_run = rt_client.start(
                project="med-jepa",
                name=out_dir.name,
                model=f"physjepa-{args.model_id.split('/')[-1]}",
                config=vars(args),
                datasets=["aimi-echonet-dynamic", "aimi-echonet-pediatric", "aimi-echonet-tee-view", "blender-us-aug-v1"],
            )
            print(f"[runtrack] Started run id={rt_run.id}", flush=True)
        except Exception as e:
            print(f"[runtrack] Warning: {e}", flush=True)

    train_paths = [x[0] for x in dyn["TRAIN"]]
    t0 = time.time()
    history = []

    model.train()
    for step in range(1, args.steps + 1):
        idxs = rng.integers(0, len(train_paths), size=args.batch_size)
        clean_clips, occ_clips = [], []
        for idx in idxs:
            fr = decode_clip_frames(train_paths[int(idx)], num_frames=args.frames)
            clean_clips.append(np.stack(fr, axis=0))
            tu, cu = aug_bank[int(rng.integers(0, len(aug_bank)))]
            occ_clips.append(np.stack(apply_blender_occlusion(fr, tu, cu), axis=0))

        x_clean = prep_batch(clean_clips)
        x_occ = prep_batch(occ_clips)

        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            h_tgt_clean = forward_video_tokens(teacher, x_clean).float()
            h_tgt_occ = forward_video_tokens(teacher, x_occ).float()
            # Ground-truth appearance/occlusion residual in teacher space
            app_delta_gt = h_tgt_occ - h_tgt_clean

        zp_occ, za_occ = model(x_occ)
        zp_cln, za_cln = model(x_clean)

        # 1. Occlusion-invariant physics loss: z_phys(occ) -> h_tgt_clean
        loss_phys_occ = F.mse_loss(F.layer_norm(zp_occ, (dim,)), F.layer_norm(h_tgt_clean, (dim,)))
        # 2. Clean anchor loss: z_phys(clean) stays aligned to clean physics
        loss_phys_anchor = F.mse_loss(F.layer_norm(zp_cln, (dim,)), F.layer_norm(h_tgt_clean, (dim,)))
        # 3. Orthogonal factorization: Cov(z_phys, z_app) -> 0
        loss_orth = 0.5 * (
            cross_cov_orthogonality_loss(zp_occ, za_occ) + cross_cov_orthogonality_loss(zp_cln, za_cln)
        )
        # 4. Nuisance routing: z_app(occ) predicts the occlusion appearance shift; z_app(clean) predicts ~0
        loss_app = F.mse_loss(model.app_res_head(za_occ), app_delta_gt) + 0.5 * F.mse_loss(
            model.app_res_head(za_cln), torch.zeros_like(app_delta_gt)
        )
        # 5. SIGReg on z_phys (prevents collapse)
        loss_reg = sigreg_loss(zp_occ)

        loss = (
            loss_phys_occ
            + args.anchor_w * loss_phys_anchor
            + args.orth_w * loss_orth
            + args.app_w * loss_app
            + args.sigreg_w * loss_reg
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(backbone_params + head_params, 1.0)
        opt.step()
        sched.step()

        if step % 100 == 0 or step == 1 or step == args.steps:
            with torch.no_grad():
                cos_occ = float(F.cosine_similarity(zp_occ, h_tgt_clean, dim=-1).mean().item())
                erank_p = effective_rank_fp32(zp_occ)
                erank_a = effective_rank_fp32(za_occ)
            rec = {
                "step": step,
                "loss": round(float(loss.item()), 5),
                "loss_phys_occ": round(float(loss_phys_occ.item()), 5),
                "loss_orth": round(float(loss_orth.item()), 5),
                "loss_app": round(float(loss_app.item()), 5),
                "cos_occ_to_clean": round(cos_occ, 5),
                "rank_phys": round(erank_p, 2),
                "rank_app": round(erank_a, 2),
                "elapsed_s": round(time.time() - t0, 1),
            }
            history.append(rec)
            print(f"[step {step:4d}/{args.steps}] {rec}", flush=True)
            if rt_run is not None:
                rt_run.log(step, metrics={k: float(v) for k, v in rec.items() if k != "step"})

    torch.save({"model": model.state_dict(), "args": vars(args)}, out_dir / f"physjepa_seed{args.seed}.pt")

    # --- Full Meanpool(z_phys) Gate + Disentanglement Audit ---
    model.eval()
    print("\n=== Running PhysJEPA Meanpool(z_phys) Gate & Disentanglement Audit ===", flush=True)

    @torch.no_grad()
    def encode_both(paths, apply_occ=False, batch_size=8):
        erng = np.random.default_rng(99)
        vp_list, va_list = [], []
        for start in range(0, len(paths), batch_size):
            batch_clips = []
            for vp in paths[start : start + batch_size]:
                fr = decode_clip_frames(vp, num_frames=args.frames)
                if apply_occ:
                    tu, cu = aug_bank[int(erng.integers(0, len(aug_bank)))]
                    fr = apply_blender_occlusion(fr, tu, cu)
                batch_clips.append(np.stack(fr, axis=0))
            xb = prep_batch(batch_clips)
            zp, za = model(xb)
            vp_list.append(zp.mean(dim=1).cpu().numpy())
            va_list.append(za.mean(dim=1).cpu().numpy())
        return np.concatenate(vp_list, axis=0), np.concatenate(va_list, axis=0)

    Xp_tr, Xa_tr = encode_both([x[0] for x in dyn["TRAIN"]])
    y_tr = np.array([x[1] for x in dyn["TRAIN"]], dtype=np.float32)
    Xp_va, Xa_va = encode_both([x[0] for x in dyn["VAL"]])
    y_va = np.array([x[1] for x in dyn["VAL"]], dtype=np.float32)
    Xp_te, Xa_te = encode_both([x[0] for x in dyn["TEST"]])
    y_te = np.array([x[1] for x in dyn["TEST"]], dtype=np.float32)
    Xp_te_occ, Xa_te_occ = encode_both([x[0] for x in dyn["TEST"]], apply_occ=True)

    r100 = fit_eval_ridge(Xp_tr, y_tr, Xp_va, y_va, Xp_te, y_te)
    occ_preds = r100["model"].predict(r100["scaler"].transform(Xp_te_occ))
    occ_mae = float(mean_absolute_error(y_te, occ_preds))
    occ_r2 = float(r2_score(y_te, occ_preds))

    # Disentanglement audit: (1) z_app LVEF MAE (should be much worse than z_phys!),
    # (2) linear occlusion-detection AUROC on z_phys (lower = more invariant) vs z_app (higher = absorbed shadow)
    r_app_lvef = fit_eval_ridge(Xa_tr, y_tr, Xa_va, y_va, Xa_te, y_te)
    y_occ_cls = np.concatenate([np.zeros(len(Xp_te)), np.ones(len(Xp_te_occ))])
    def occ_detect_auroc(Z_cln, Z_occ):
        Z = np.concatenate([Z_cln, Z_occ], axis=0)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        aucs = []
        for tr_i, te_i in skf.split(Z, y_occ_cls):
            sc = StandardScaler()
            clf = LogisticRegression(max_iter=500)
            clf.fit(sc.fit_transform(Z[tr_i]), y_occ_cls[tr_i])
            aucs.append(float(roc_auc_score(y_occ_cls[te_i], clf.predict_proba(sc.transform(Z[te_i]))[:, 1])))
        return round(float(np.mean(aucs)), 4)

    auroc_phys_occ = occ_detect_auroc(Xp_te, Xp_te_occ)
    auroc_app_occ = occ_detect_auroc(Xa_te, Xa_te_occ)

    low_label = {}
    for fn_name, frac in (("5pct", 0.05), ("1pct", 0.01)):
        maes = []
        n_sub = max(20, int(round(len(Xp_tr) * frac)))
        for s in (0, 1, 2):
            idx = np.random.default_rng(s).choice(len(Xp_tr), size=n_sub, replace=False)
            maes.append(fit_eval_ridge(Xp_tr[idx], y_tr[idx], Xp_va, y_va, Xp_te, y_te)["test_mae"])
        low_label[fn_name] = {"mae_mean": round(float(np.mean(maes)), 4), "mae_sd": round(float(np.std(maes)), 4)}

    ped = load_echonet_pediatric_a4c(Path(args.pediatric_dir))
    r_ped = fit_eval_ridge(
        encode_both([x[0] for x in ped["TRAIN"]])[0], np.array([x[1] for x in ped["TRAIN"]], dtype=np.float32),
        encode_both([x[0] for x in ped["VAL"]])[0], np.array([x[1] for x in ped["VAL"]], dtype=np.float32),
        encode_both([x[0] for x in ped["TEST"]])[0], np.array([x[1] for x in ped["TEST"]], dtype=np.float32),
    )

    tee_paths, tee_y = load_tee_view(Path(args.tee_dir))
    Xt, _ = encode_both(tee_paths)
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
        "echonet_dynamic_blender_occluded": {
            "test_mae": round(occ_mae, 4),
            "test_r2": round(occ_r2, 4),
            "mae_degradation": round(occ_mae - r100["test_mae"], 4),
        },
        "echonet_pediatric_a4c": {"test_mae": r_ped["test_mae"], "test_r2": r_ped["test_r2"]},
        "echonet_tee_view_5fold": {"balanced_acc_mean": round(float(np.mean(tee_accs)), 4), "balanced_acc_sd": round(float(np.std(tee_accs)), 4)},
        "disentanglement_audit": {
            "z_phys_lvef_mae": r100["test_mae"],
            "z_app_lvef_mae": r_app_lvef["test_mae"],
            "z_phys_occ_detect_auroc": auroc_phys_occ,
            "z_app_occ_detect_auroc": auroc_app_occ,
        },
    }
    print(json.dumps(eval_summary, indent=2), flush=True)
    (out_dir / "results.json").write_text(json.dumps({"args": vars(args), "history": history, "eval": eval_summary}, indent=2))
    gcs_sync(out_dir, gcs_uri)

    if rt_run is not None:
        rt_run.log(
            args.steps + 1,
            metrics={
                "dyn_100_mae": r100["test_mae"],
                "dyn_5pct_mae": low_label["5pct"]["mae_mean"],
                "dyn_1pct_mae": low_label["1pct"]["mae_mean"],
                "dyn_occ_mae": round(occ_mae, 4),
                "dyn_occ_degradation": round(occ_mae - r100["test_mae"], 4),
                "ped_mae": r_ped["test_mae"],
                "tee_bacc": eval_summary["echonet_tee_view_5fold"]["balanced_acc_mean"],
                "z_app_lvef_mae": r_app_lvef["test_mae"],
                "z_phys_occ_auroc": auroc_phys_occ,
                "z_app_occ_auroc": auroc_app_occ,
            },
        )
        rt_run.finish(status="completed", links={"gcs_results": https_uri})
    print(f"[DONE] PhysJEPA finished -> {out_dir / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
