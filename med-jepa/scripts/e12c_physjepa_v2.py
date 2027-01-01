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
"""E12c: PhysJEPA v2 — Spatial Token-Level Hard/Noise Gating + GRL Shadow-Blindness + Time Readout.

Incorporates all five empirical lessons from E9b-E12b:
  1. Spatial token-level supervision for z_hard (exact 1 - transmission.npy shadow map per tubelet)
     and z_noise (exact clutter.npy map per tubelet) — replacing the clip-level scalar from E12b.
  2. Pre-block occlusion-aware token gating INSIDE the backbone (before the last 4 unfrozen blocks):
     splits the encoder into frozen early blocks + last K unfrozen blocks, predicts per-token
     p_hard & p_noise from h_mid.detach(), and softly gates shadowed tokens toward a learnable
     inpaint/occlusion token BEFORE the last K attention blocks — eliminating redundant extra layers.
  3. Gradient-Reversal (GRL) shadow discriminator directly on z_soft:
     actively drives z_soft_occ_auroc down toward 0.50 (shadow-blind physics) while HardTokenHead
     maximizes spatial shadow localization.
  4. Phase-preserving `time_readout` (4 temporal bins across the cardiac cycle, matching E9d)
     reported alongside plain `meanpool(z_soft)`.
  5. Real-data clean anchoring + SIGReg on z_soft (preserving full effective rank ~90+).
"""

import argparse
import copy
import csv
import hashlib
import json
import math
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
# Data & Spatial Token-Level Blender Ground-Truth Helpers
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


def apply_blender_occlusion_spatial(
    frames: list[np.ndarray], trans_u8: np.ndarray, clutter_u8: np.ndarray
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Return (occ_frames, hard_shadow_map (T, H_m, W_m), noise_clutter_map (T, H_m, W_m))."""
    out = []
    T = min(len(frames), trans_u8.shape[0])
    hard_maps, noise_maps = [], []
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
        noise_maps.append(clutter_u8[ti].astype(np.float32) / 255.0)
    return out, np.stack(hard_maps, axis=0), np.stack(noise_maps, axis=0)


def downsample_maps_to_tokens(maps_thw: torch.Tensor, n_tokens: int, t_tokens: int = 8) -> torch.Tensor:
    """Downsample (B, T, H, W) spatial maps to (B, n_tokens) matching the ViT tubelet grid."""
    B = maps_thw.shape[0]
    s_sq = n_tokens // t_tokens
    S = int(round(math.sqrt(s_sq)))
    assert t_tokens * S * S == n_tokens, f"Unexpected token count {n_tokens} for t={t_tokens}"
    x = maps_thw.unsqueeze(1)  # (B, 1, T, H, W)
    pooled = F.adaptive_avg_pool3d(x, (t_tokens, S, S))  # (B, 1, t_tokens, S, S)
    return pooled.reshape(B, n_tokens)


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
# Pinned EchoJEPA / V-JEPA 2 Loader + Mid-Backbone Hook for Pre-Block Gating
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


# ---------------------------------------------------------------------------
# Gradient Reversal Layer (GRL) & PhysJEPA v2
# ---------------------------------------------------------------------------


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lam * grad_output, None


def grad_reverse(x: torch.Tensor, lam: float = 1.0) -> torch.Tensor:
    return _GradReverse.apply(x, lam)


class PhysJEPAv2(nn.Module):
    """Spatial Token-Level Hard/Noise Gating INSIDE the Backbone + GRL Shadow-Blindness.

    Uses a clean forward pre-hook on the first unfrozen transformer block (`layers[-unfreeze]`):
      1. Frozen early blocks produce intermediate tokens `h_mid` (B, N, D).
      2. Detached `HardTokenHead(h_mid.detach())` predicts per-token rigid-shadow probability
         `p_hard` in [0, 1] and `NoiseTokenHead(h_mid.detach())` predicts per-token clutter `p_noise`.
      3. Before entering the last `unfreeze` transformer blocks, shadowed tokens are softly gated
         toward a learnable occlusion/inpaint token:
             h_in = (1 - g) * h_mid + g * inpaint_tok,   where g = sigmoid(gate_alpha) * p_hard
         so the backbone's own last 4 spatio-temporal attention blocks inpaint hidden heart motion
         from unoccluded neighboring tokens!
      4. A Gradient-Reversal discriminator on `z_soft = meanpool(h_out)` actively forces `z_soft`
         to be shadow-blind (`z_soft_occ_auroc -> 0.50`).
    """

    def __init__(self, backbone: nn.Module, dim: int, unfreeze: int = 4):
        super().__init__()
        self.backbone = backbone
        self.dim = dim
        self.unfreeze = unfreeze

        # Spatial per-token rigid occluder (ribs) & clutter (trash) predictors
        self.hard_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 128), nn.GELU(), nn.Linear(128, 1))
        self.noise_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 128), nn.GELU(), nn.Linear(128, 1))

        # Learnable inpaint token + gating strength (starts gentle at sigmoid(-1.5) ~ 0.18)
        self.inpaint_tok = nn.Parameter(torch.zeros(1, 1, dim))
        self.gate_alpha = nn.Parameter(torch.tensor(-1.5))

        # GRL shadow discriminator on z_soft (forces z_soft to fool the shadow detector!)
        self.occ_disc = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 256),
            nn.GELU(),
            nn.Linear(256, 1),
        )

        self._last_p_hard = None
        self._last_p_noise = None
        self._last_hard_feat = None
        self._last_noise_feat = None

        # Register pre-hook on the first unfrozen block so gating happens INSIDE the backbone!
        layers = get_encoder_layers(self.backbone)
        target_blk = layers[-unfreeze]
        target_blk.register_forward_pre_hook(self._pre_block_gate_hook)

    def _pre_block_gate_hook(self, module, inputs):
        h_mid = inputs[0]  # (B, N, D)
        h_det = h_mid.detach().float()
        # Predict per-token spatial shadow & clutter probabilities
        hard_logits = self.hard_head(h_det).squeeze(-1)   # (B, N)
        noise_logits = self.noise_head(h_det).squeeze(-1)  # (B, N)
        p_hard = torch.sigmoid(hard_logits)
        p_noise = torch.sigmoid(noise_logits)

        self._last_p_hard = p_hard
        self._last_p_noise = p_noise

        # Softly gate heavily shadowed tokens toward learnable inpaint_tok before last 4 blocks
        alpha = torch.sigmoid(self.gate_alpha)
        g = (alpha * p_hard.detach()).unsqueeze(-1).to(h_mid.dtype)
        inpaint = self.inpaint_tok.to(h_mid.dtype).expand_as(h_mid)
        h_gated = (1.0 - g) * h_mid + g * inpaint
        return (h_gated,) + inputs[1:]

    def forward(self, pixel_values_videos: torch.Tensor):
        z_soft = forward_video_tokens(self.backbone, pixel_values_videos).float()  # (B, N, D)
        return z_soft, self._last_p_hard, self._last_p_noise


def sigreg_loss(z: torch.Tensor) -> torch.Tensor:
    zf = z.float().reshape(-1, z.shape[-1])
    zf = zf - zf.mean(dim=0, keepdim=True)
    std = torch.sqrt(zf.var(dim=0) + 1e-4)
    var_term = F.relu(1.0 - std).mean()
    cov = (zf.T @ zf) / max(zf.shape[0] - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    return var_term + (off_diag ** 2).mean()


@torch.no_grad()
def effective_rank_fp32(z: torch.Tensor) -> float:
    zf = z.float().reshape(-1, z.shape[-1])
    zf = zf - zf.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(zf)
    p = (s ** 2) / (s ** 2).sum().clamp_min(1e-12)
    return float((-(p * p.clamp_min(1e-12).log()).sum()).exp().item())


def tokens_to_mean_and_time(toks: torch.Tensor, t_tokens: int = 8, n_bins: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Return (meanpool (B, D), time_readout (B, n_bins * D)) matching E9d phase-preserving readout."""
    B, N, D = toks.shape
    mean_v = toks.mean(dim=1).cpu().numpy()
    s_per_t = N // t_tokens
    if t_tokens * s_per_t == N and t_tokens % n_bins == 0:
        t_seq = toks.reshape(B, t_tokens, s_per_t, D).mean(dim=2)  # (B, t_tokens, D)
        binned = t_seq.reshape(B, n_bins, t_tokens // n_bins, D).mean(dim=2).reshape(B, n_bins * D)
        time_v = binned.cpu().numpy()
    else:
        time_v = mean_v
    return mean_v, time_v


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
    p.add_argument("--model-id", default=ECHO)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--unfreeze", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--head-lr", type=float, default=3e-4)
    p.add_argument("--anchor-w", type=float, default=0.5)
    p.add_argument("--grl-w", type=float, default=0.15)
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
    model = PhysJEPAv2(backbone, dim=dim, unfreeze=args.unfreeze).to(device)

    backbone_params = [ps for ps in model.backbone.parameters() if ps.requires_grad]
    head_params = [ps for n, ps in model.named_parameters() if ps.requires_grad and not n.startswith("backbone.")]
    opt = torch.optim.AdamW(
        [{"params": backbone_params, "lr": args.lr}, {"params": head_params, "lr": args.head_lr}],
        weight_decay=0.05,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.steps, 1))

    rt_run = None
    if runtrack is not None:
        try:
            rt_client = runtrack.Client(os.environ.get("RUNTRACK_URL", "http://127.0.0.1:8765"))
            rt_run = rt_client.start(
                project="med-jepa",
                name=out_dir.name,
                model=f"physjepa-v2-{args.model_id.split('/')[-1]}",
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
        clean_clips, occ_clips, h_maps, n_maps = [], [], [], []
        for idx in idxs:
            fr = decode_clip_frames(train_paths[int(idx)], num_frames=args.frames)
            clean_clips.append(np.stack(fr, axis=0))
            tu, cu = aug_bank[int(rng.integers(0, len(aug_bank)))]
            occ_fr, hm, nm = apply_blender_occlusion_spatial(fr, tu, cu)
            occ_clips.append(np.stack(occ_fr, axis=0))
            h_maps.append(hm)
            n_maps.append(nm)

        x_clean = prep_batch(clean_clips)
        x_occ = prep_batch(occ_clips)
        gt_h_thw = torch.from_numpy(np.stack(h_maps, axis=0)).to(device)  # (B, T, H, W)
        gt_n_thw = torch.from_numpy(np.stack(n_maps, axis=0)).to(device)

        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            h_tgt_clean = forward_video_tokens(teacher, x_clean).float()

        zs_occ, ph_occ, pn_occ = model(x_occ)
        zs_cln, ph_cln, pn_cln = model(x_clean)

        N = zs_occ.shape[1]
        gt_h_tok = downsample_maps_to_tokens(gt_h_thw, N, t_tokens=8)
        gt_n_tok = downsample_maps_to_tokens(gt_n_thw, N, t_tokens=8)
        zeros_tok = torch.zeros_like(gt_h_tok)

        # 1. Soft-tissue occlusion invariance + clean anchor
        loss_soft_occ = F.mse_loss(F.layer_norm(zs_occ, (dim,)), F.layer_norm(h_tgt_clean, (dim,)))
        loss_soft_anchor = F.mse_loss(F.layer_norm(zs_cln, (dim,)), F.layer_norm(h_tgt_clean, (dim,)))

        # 2. Exact SPATIAL token-level supervision for z_hard (ribs) & z_noise (clutter)
        loss_hard = F.mse_loss(ph_occ, gt_h_tok) + F.mse_loss(ph_cln, zeros_tok)
        loss_noise = F.mse_loss(pn_occ, gt_n_tok) + F.mse_loss(pn_cln, zeros_tok)

        # 3. GRL shadow-blindness on z_soft (ramps up smoothly over first 300 steps)
        grl_lam = min(1.0, step / 300.0)
        z_both = torch.cat([zs_cln.mean(dim=1), zs_occ.mean(dim=1)], dim=0)
        y_disc = torch.cat([torch.zeros(zs_cln.shape[0], device=device), torch.ones(zs_occ.shape[0], device=device)])
        disc_logits = model.occ_disc(grad_reverse(z_both, grl_lam)).squeeze(-1)
        loss_grl = F.binary_cross_entropy_with_logits(disc_logits, y_disc)

        # 4. SIGReg on z_soft
        loss_reg = sigreg_loss(zs_occ)

        loss = (
            loss_soft_occ
            + args.anchor_w * loss_soft_anchor
            + 0.35 * (loss_hard + loss_noise)
            + args.grl_w * loss_grl
            + args.sigreg_w * loss_reg
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(backbone_params + head_params, 1.0)
        opt.step()
        sched.step()

        if step % 100 == 0 or step == 1 or step == args.steps:
            with torch.no_grad():
                cos_occ = float(F.cosine_similarity(zs_occ, h_tgt_clean, dim=-1).mean().item())
                erank = effective_rank_fp32(zs_occ)
                gate_a = float(torch.sigmoid(model.gate_alpha).item())
            rec = {
                "step": step,
                "loss": round(float(loss.item()), 5),
                "loss_soft_occ": round(float(loss_soft_occ.item()), 5),
                "loss_hard_tok": round(float(loss_hard.item()), 5),
                "loss_grl": round(float(loss_grl.item()), 5),
                "gate_alpha": round(gate_a, 4),
                "cos_occ_to_clean": round(cos_occ, 5),
                "rank_soft": round(erank, 2),
                "elapsed_s": round(time.time() - t0, 1),
            }
            history.append(rec)
            print(f"[step {step:4d}/{args.steps}] {rec}", flush=True)
            if rt_run is not None:
                rt_run.log(step, metrics={k: float(v) for k, v in rec.items() if k != "step"})

    torch.save({"model": model.state_dict(), "args": vars(args)}, out_dir / f"physjepa_v2_seed{args.seed}.pt")

    # --- Evaluation Gate: Both meanpool(z_soft) AND phase-preserving time_readout(z_soft) ---
    model.eval()
    print("\n=== Running PhysJEPA v2 Gate (meanpool + time_readout + spatial shadow audit) ===", flush=True)

    @torch.no_grad()
    def encode_all(paths, apply_occ=False, batch_size=8):
        erng = np.random.default_rng(99)
        m_list, t_list, h_list = [], [], []
        for start in range(0, len(paths), batch_size):
            batch_clips = []
            for vp in paths[start : start + batch_size]:
                fr = decode_clip_frames(vp, num_frames=args.frames)
                if apply_occ:
                    tu, cu = aug_bank[int(erng.integers(0, len(aug_bank)))]
                    fr, _, _ = apply_blender_occlusion_spatial(fr, tu, cu)
                batch_clips.append(np.stack(fr, axis=0))
            xb = prep_batch(batch_clips)
            zs, ph, _ = model(xb)
            mv, tv = tokens_to_mean_and_time(zs)
            m_list.append(mv)
            t_list.append(tv)
            h_list.append(ph.float().mean(dim=1).cpu().numpy())
        return np.concatenate(m_list, axis=0), np.concatenate(t_list, axis=0), np.concatenate(h_list, axis=0)

    Xm_tr, Xt_tr, _ = encode_all([x[0] for x in dyn["TRAIN"]])
    y_tr = np.array([x[1] for x in dyn["TRAIN"]], dtype=np.float32)
    Xm_va, Xt_va, _ = encode_all([x[0] for x in dyn["VAL"]])
    y_va = np.array([x[1] for x in dyn["VAL"]], dtype=np.float32)
    Xm_te, Xt_te, h_te_cln = encode_all([x[0] for x in dyn["TEST"]])
    y_te = np.array([x[1] for x in dyn["TEST"]], dtype=np.float32)
    Xm_te_occ, Xt_te_occ, h_te_occ = encode_all([x[0] for x in dyn["TEST"]], apply_occ=True)

    # Meanpool readout
    rm100 = fit_eval_ridge(Xm_tr, y_tr, Xm_va, y_va, Xm_te, y_te)
    occ_m_preds = rm100["model"].predict(rm100["scaler"].transform(Xm_te_occ))
    occ_m_mae = float(mean_absolute_error(y_te, occ_m_preds))
    occ_m_r2 = float(r2_score(y_te, occ_m_preds))

    # Time readout (phase-preserving, 4 bins)
    rt100 = fit_eval_ridge(Xt_tr, y_tr, Xt_va, y_va, Xt_te, y_te)
    occ_t_preds = rt100["model"].predict(rt100["scaler"].transform(Xt_te_occ))
    occ_t_mae = float(mean_absolute_error(y_te, occ_t_preds))
    occ_t_r2 = float(r2_score(y_te, occ_t_preds))

    # Low-label (5% & 1%, meanpool)
    low_label = {}
    for fn_name, frac in (("5pct", 0.05), ("1pct", 0.01)):
        maes = []
        n_sub = max(20, int(round(len(Xm_tr) * frac)))
        for s in (0, 1, 2):
            idx = np.random.default_rng(s).choice(len(Xm_tr), size=n_sub, replace=False)
            maes.append(fit_eval_ridge(Xm_tr[idx], y_tr[idx], Xm_va, y_va, Xm_te, y_te)["test_mae"])
        low_label[fn_name] = {"mae_mean": round(float(np.mean(maes)), 4), "mae_sd": round(float(np.std(maes)), 4)}

    # Shadow-blindness audit: linear classifier on z_soft (lower = more shadow-blind!) vs HardHead AUROC (~0.99)
    y_occ_cls = np.concatenate([np.zeros(len(Xm_te)), np.ones(len(Xm_te_occ))])
    Z_both = np.concatenate([Xm_te, Xm_te_occ], axis=0)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    aucs = []
    for tr_i, te_i in skf.split(Z_both, y_occ_cls):
        sc = StandardScaler()
        clf = LogisticRegression(max_iter=500)
        clf.fit(sc.fit_transform(Z_both[tr_i]), y_occ_cls[tr_i])
        aucs.append(float(roc_auc_score(y_occ_cls[te_i], clf.predict_proba(sc.transform(Z_both[te_i]))[:, 1])))
    z_soft_occ_auroc = round(float(np.mean(aucs)), 4)
    hard_head_auroc = round(float(roc_auc_score(y_occ_cls, np.concatenate([h_te_cln, h_te_occ]))), 4)

    ped = load_echonet_pediatric_a4c(Path(args.pediatric_dir))
    r_ped = fit_eval_ridge(
        encode_all([x[0] for x in ped["TRAIN"]])[0], np.array([x[1] for x in ped["TRAIN"]], dtype=np.float32),
        encode_all([x[0] for x in ped["VAL"]])[0], np.array([x[1] for x in ped["VAL"]], dtype=np.float32),
        encode_all([x[0] for x in ped["TEST"]])[0], np.array([x[1] for x in ped["TEST"]], dtype=np.float32),
    )

    tee_paths, tee_y = load_tee_view(Path(args.tee_dir))
    Xtee, _, _ = encode_all(tee_paths)
    tee_accs = []
    for tr_i, te_i in skf.split(Xtee, tee_y):
        sc = StandardScaler()
        clf = LogisticRegression(max_iter=1000, C=1.0)
        clf.fit(sc.fit_transform(Xtee[tr_i]), tee_y[tr_i])
        tee_accs.append(float(balanced_accuracy_score(tee_y[te_i], clf.predict(sc.transform(Xtee[te_i])))))

    eval_summary = {
        "meanpool": {
            "dyn_100_mae": rm100["test_mae"],
            "dyn_100_r2": rm100["test_r2"],
            "dyn_occ_mae": round(occ_m_mae, 4),
            "dyn_occ_r2": round(occ_m_r2, 4),
            "mae_degradation": round(occ_m_mae - rm100["test_mae"], 4),
            "low_label": low_label,
        },
        "time_readout": {
            "dyn_100_mae": rt100["test_mae"],
            "dyn_100_r2": rt100["test_r2"],
            "dyn_occ_mae": round(occ_t_mae, 4),
            "dyn_occ_r2": round(occ_t_r2, 4),
            "mae_degradation": round(occ_t_mae - rt100["test_mae"], 4),
        },
        "echonet_pediatric_a4c": {"test_mae": r_ped["test_mae"], "test_r2": r_ped["test_r2"]},
        "echonet_tee_view_5fold": {"balanced_acc_mean": round(float(np.mean(tee_accs)), 4), "balanced_acc_sd": round(float(np.std(tee_accs)), 4)},
        "disentanglement_audit": {
            "z_soft_occ_auroc": z_soft_occ_auroc,
            "hard_head_occ_auroc": hard_head_auroc,
            "learned_gate_alpha": round(float(torch.sigmoid(model.gate_alpha).item()), 4),
        },
    }
    print(json.dumps(eval_summary, indent=2), flush=True)
    (out_dir / "results.json").write_text(json.dumps({"args": vars(args), "history": history, "eval": eval_summary}, indent=2))
    synced = gcs_sync(out_dir, gcs_uri)

    if rt_run is not None:
        rt_run.log(
            args.steps + 1,
            metrics={
                "mean_dyn_100_mae": rm100["test_mae"],
                "mean_dyn_occ_mae": round(occ_m_mae, 4),
                "time_dyn_100_mae": rt100["test_mae"],
                "time_dyn_occ_mae": round(occ_t_mae, 4),
                "dyn_5pct_mae": low_label["5pct"]["mae_mean"],
                "dyn_1pct_mae": low_label["1pct"]["mae_mean"],
                "ped_mae": r_ped["test_mae"],
                "tee_bacc": eval_summary["echonet_tee_view_5fold"]["balanced_acc_mean"],
                "z_soft_occ_auroc": z_soft_occ_auroc,
                "hard_head_occ_auroc": hard_head_auroc,
            },
        )
        rt_run.finish(status="completed", links={"gcs_results": https_uri} if synced else {})
    print(f"[DONE] PhysJEPA v2 finished -> {out_dir / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
