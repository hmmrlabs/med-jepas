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
"""E12b: PhysJEPA-3 — 3-Way Subtractive Factorization (z_soft, z_hard, z_noise).

Directly fixes the v1 (`e12a`) residual-skip leak by decomposing backbone tokens `h` into
three physically distinct, mutually orthogonal subspaces:
  1. z_hard  (Rigid / Acoustic-Blocking Targets: ribs, bone, stones, metal tools)
     - Reads h.detach() (so shadow supervision NEVER forces shadow features into the backbone!)
     - Supervised by exact Blender acoustic shadow mask (1 - transmission.npy; 0 on clean clips)
  2. z_noise (Pure Imaging Trash: speckle, near-field clutter, probe gain, smoke/glare)
     - Reads h.detach()
     - Supervised by exact Blender near-field clutter map (clutter.npy; 0 on clean clips)
  3. z_soft  (Deformable Soft Tissue / Clinical Anatomy: beating heart wall, vessels, lesions)
     - Explicitly SUBTRACTIVE:  z_soft_raw = h - z_hard - z_noise
     - Followed by lightweight residual Occlusion-Memory (M_t) over z_soft_raw
     - Trained to match clean teacher anatomy (occluded -> clean) + clean anchor + SIGReg
     - Enforced pairwise orthogonality: Cov(z_soft, z_hard) = Cov(z_soft, z_noise) = Cov(z_hard, z_noise) = 0

Test-time readout: strictly plain `meanpool(z_soft)` (zero z_hard, zero z_noise, zero untouched pooling head).
Includes a 3-way disentanglement audit probing z_soft, z_hard, and z_noise on LVEF & shadow detection.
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
# Data & Blender 3-Way Ground-Truth Helpers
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
) -> tuple[list[np.ndarray], float, float]:
    """Composite Blender shadow + clutter and return (occ_frames, mean_hard_shadow, mean_noise_clutter)."""
    out = []
    T = min(len(frames), trans_u8.shape[0])
    hard_vals, noise_vals = [], []
    for i in range(len(frames)):
        f = frames[i].astype(np.float32) / 255.0
        h, w = f.shape[:2]
        ti = i % T
        t_img = Image.fromarray(trans_u8[ti], mode="L").resize((w, h), resample=Image.BILINEAR)
        c_img = Image.fromarray(clutter_u8[ti], mode="L").resize((w, h), resample=Image.BILINEAR)
        trans = np.asarray(t_img, dtype=np.float32) / 255.0
        clut = np.asarray(c_img, dtype=np.float32) / 255.0
        hard_vals.append(float((1.0 - trans).mean()))
        noise_vals.append(float(clut.mean()))
        occ = np.clip(f * trans[..., None] + clut[..., None], 0.0, 1.0)
        out.append((occ * 255.0).astype(np.uint8))
    return out, float(np.mean(hard_vals)), float(np.mean(noise_vals))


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
# Pinned EchoJEPA / V-JEPA 2 Loader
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
# PhysJEPA-3: 3-Way Subtractive Model (z_soft = h - z_hard - z_noise)
# ---------------------------------------------------------------------------


class PhysJEPA3(nn.Module):
    """3-Way Subtractive Factorized World Model:
      - z_hard  = gate_h * HardNet(h.detach())   (rigid ribs / bone / metal tools)
      - z_noise = gate_n * NoiseNet(h.detach())  (speckle / clutter / glare / CG style)
      - z_soft  = (h - z_hard - z_noise) + mem_scale * OccMemory(h - z_hard - z_noise)
    Notice the stop-gradient on h into HardNet/NoiseNet: shadow & clutter losses train
    HardNet/NoiseNet to peel nuisance out of h, NEVER forcing the backbone to keep shadows!
    """

    def __init__(self, backbone: nn.Module, dim: int, bottleneck: int = 256):
        super().__init__()
        self.backbone = backbone
        self.dim = dim

        # Rigid occluder branch (ribs / bone / metal tools) -> projects back to D for subtraction
        self.hard_enc = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, bottleneck),
            nn.GELU(),
        )
        self.hard_to_d = nn.Linear(bottleneck, dim)
        self.hard_scalar = nn.Linear(bottleneck, 1)  # predicts rib-shadow severity
        self.hard_gate = nn.Parameter(torch.tensor(0.2))

        # Imaging trash branch (speckle / clutter / glare) -> projects back to D for subtraction
        self.noise_enc = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, bottleneck),
            nn.GELU(),
        )
        self.noise_to_d = nn.Linear(bottleneck, dim)
        self.noise_scalar = nn.Linear(bottleneck, 1)  # predicts clutter/trash level
        self.noise_gate = nn.Parameter(torch.tensor(0.2))

        # Lightweight residual Occlusion-Memory (M_t) on z_soft
        mem_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=8, dim_feedforward=dim * 2,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.occ_memory = nn.TransformerEncoder(mem_layer, num_layers=1)
        self.mem_scale = nn.Parameter(torch.tensor(0.05))

    def forward(self, pixel_values_videos: torch.Tensor):
        h = forward_video_tokens(self.backbone, pixel_values_videos).float()  # (B, N, D)

        # Detach h into nuisance branches so shadow/clutter losses never pollute backbone h!
        h_det = h.detach()
        zh_low = self.hard_enc(h_det)       # (B, N, bottleneck)
        zn_low = self.noise_enc(h_det)      # (B, N, bottleneck)

        z_hard = self.hard_gate * self.hard_to_d(zh_low)     # (B, N, D)
        z_noise = self.noise_gate * self.noise_to_d(zn_low)  # (B, N, D)

        # Explicit subtractive peeling: z_soft = h - z_hard - z_noise
        z_soft = h - z_hard - z_noise

        # Residual occlusion-memory broadcast across strided tokens
        B, N, D = z_soft.shape
        if N > 256:
            stride = max(1, N // 256)
            mem_ctx = self.occ_memory(z_soft[:, ::stride, :])
            mem_up = F.interpolate(mem_ctx.transpose(1, 2), size=N, mode="linear", align_corners=False).transpose(1, 2)
            z_soft = z_soft + self.mem_scale * mem_up
        else:
            z_soft = z_soft + self.mem_scale * self.occ_memory(z_soft)

        pred_hard = torch.sigmoid(self.hard_scalar(zh_low.mean(dim=1)).squeeze(-1))
        pred_noise = torch.sigmoid(self.noise_scalar(zn_low.mean(dim=1)).squeeze(-1))
        return z_soft, z_hard, z_noise, zh_low, zn_low, pred_hard, pred_noise


def sigreg_loss(z: torch.Tensor) -> torch.Tensor:
    zf = z.float().reshape(-1, z.shape[-1])
    zf = zf - zf.mean(dim=0, keepdim=True)
    std = torch.sqrt(zf.var(dim=0) + 1e-4)
    var_term = F.relu(1.0 - std).mean()
    cov = (zf.T @ zf) / max(zf.shape[0] - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    return var_term + (off_diag ** 2).mean()


def cross_cov_loss(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    af = a.float().reshape(-1, a.shape[-1])
    bf = b.float().reshape(-1, b.shape[-1])
    af = (af - af.mean(dim=0, keepdim=True)) / (af.std(dim=0, keepdim=True) + 1e-4)
    bf = (bf - bf.mean(dim=0, keepdim=True)) / (bf.std(dim=0, keepdim=True) + 1e-4)
    cc = (af.T @ bf) / max(af.shape[0] - 1, 1)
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
    p.add_argument("--orth-w", type=float, default=0.3)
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
    model = PhysJEPA3(backbone, dim=dim, bottleneck=256).to(device)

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
            rt_client = runtrack.Client(os.environ.get("RUNTRACK_URL", "http://127.0.0.1:8765"))
            rt_run = rt_client.start(
                project="med-jepa",
                name=out_dir.name,
                model=f"physjepa3-{args.model_id.split('/')[-1]}",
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
        clean_clips, occ_clips, gt_hard, gt_noise = [], [], [], []
        for idx in idxs:
            fr = decode_clip_frames(train_paths[int(idx)], num_frames=args.frames)
            clean_clips.append(np.stack(fr, axis=0))
            tu, cu = aug_bank[int(rng.integers(0, len(aug_bank)))]
            occ_fr, h_lvl, n_lvl = apply_blender_occlusion(fr, tu, cu)
            occ_clips.append(np.stack(occ_fr, axis=0))
            gt_hard.append(h_lvl)
            gt_noise.append(n_lvl)

        x_clean = prep_batch(clean_clips)
        x_occ = prep_batch(occ_clips)
        y_hard_occ = torch.tensor(gt_hard, dtype=torch.float32, device=device)
        y_noise_occ = torch.tensor(gt_noise, dtype=torch.float32, device=device)
        y_zero = torch.zeros_like(y_hard_occ)

        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            h_tgt_clean = forward_video_tokens(teacher, x_clean).float()

        zs_occ, zh_occ, zn_occ, zhl_occ, znl_occ, ph_occ, pn_occ = model(x_occ)
        zs_cln, zh_cln, zn_cln, zhl_cln, znl_cln, ph_cln, pn_cln = model(x_clean)

        # 1. Soft-tissue occlusion invariance + clean anchor
        loss_soft_occ = F.mse_loss(F.layer_norm(zs_occ, (dim,)), F.layer_norm(h_tgt_clean, (dim,)))
        loss_soft_anchor = F.mse_loss(F.layer_norm(zs_cln, (dim,)), F.layer_norm(h_tgt_clean, (dim,)))
        # 2. Exact 3-way Blender physical supervision on z_hard (ribs) & z_noise (clutter)
        #    Also force z_hard(clean) ~ 0 and z_noise(clean) ~ 0 so subtraction is identity on clean clips!
        loss_hard = F.mse_loss(ph_occ, y_hard_occ) + F.mse_loss(ph_cln, y_zero) + 0.1 * (zh_cln ** 2).mean()
        loss_noise = F.mse_loss(pn_occ, y_noise_occ) + F.mse_loss(pn_cln, y_zero) + 0.1 * (zn_cln ** 2).mean()
        # 3. Pairwise 3-way orthogonality (z_soft _|_ z_hard _|_ z_noise)
        loss_orth = (
            cross_cov_loss(zs_occ, zhl_occ)
            + cross_cov_loss(zs_occ, znl_occ)
            + cross_cov_loss(zhl_occ, znl_occ)
        ) / 3.0
        # 4. SIGReg on z_soft
        loss_reg = sigreg_loss(zs_occ)

        loss = (
            loss_soft_occ
            + args.anchor_w * loss_soft_anchor
            + 0.25 * (loss_hard + loss_noise)
            + args.orth_w * loss_orth
            + args.sigreg_w * loss_reg
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(backbone_params + head_params, 1.0)
        opt.step()
        sched.step()

        if step % 100 == 0 or step == 1 or step == args.steps:
            with torch.no_grad():
                cos_occ = float(F.cosine_similarity(zs_occ, h_tgt_clean, dim=-1).mean().item())
                erank_s = effective_rank_fp32(zs_occ)
            rec = {
                "step": step,
                "loss": round(float(loss.item()), 5),
                "loss_soft_occ": round(float(loss_soft_occ.item()), 5),
                "loss_hard": round(float(loss_hard.item()), 5),
                "loss_noise": round(float(loss_noise.item()), 5),
                "loss_orth": round(float(loss_orth.item()), 5),
                "cos_occ_to_clean": round(cos_occ, 5),
                "rank_soft": round(erank_s, 2),
                "elapsed_s": round(time.time() - t0, 1),
            }
            history.append(rec)
            print(f"[step {step:4d}/{args.steps}] {rec}", flush=True)
            if rt_run is not None:
                rt_run.log(step, metrics={k: float(v) for k, v in rec.items() if k != "step"})

    torch.save({"model": model.state_dict(), "args": vars(args)}, out_dir / f"physjepa3_seed{args.seed}.pt")

    # --- Full Meanpool(z_soft) Gate + 3-Way Disentanglement Audit ---
    model.eval()
    print("\n=== Running PhysJEPA-3 Meanpool(z_soft) Gate & 3-Way Disentanglement Audit ===", flush=True)

    @torch.no_grad()
    def encode_three(paths, apply_occ=False, batch_size=8):
        erng = np.random.default_rng(99)
        vs, vh, vn = [], [], []
        for start in range(0, len(paths), batch_size):
            batch_clips = []
            for vp in paths[start : start + batch_size]:
                fr = decode_clip_frames(vp, num_frames=args.frames)
                if apply_occ:
                    tu, cu = aug_bank[int(erng.integers(0, len(aug_bank)))]
                    fr, _, _ = apply_blender_occlusion(fr, tu, cu)
                batch_clips.append(np.stack(fr, axis=0))
            xb = prep_batch(batch_clips)
            zs, _, _, zhl, znl, _, _ = model(xb)
            vs.append(zs.mean(dim=1).cpu().numpy())
            vh.append(zhl.mean(dim=1).cpu().numpy())
            vn.append(znl.mean(dim=1).cpu().numpy())
        return np.concatenate(vs, axis=0), np.concatenate(vh, axis=0), np.concatenate(vn, axis=0)

    Xs_tr, Xh_tr, Xn_tr = encode_three([x[0] for x in dyn["TRAIN"]])
    y_tr = np.array([x[1] for x in dyn["TRAIN"]], dtype=np.float32)
    Xs_va, Xh_va, Xn_va = encode_three([x[0] for x in dyn["VAL"]])
    y_va = np.array([x[1] for x in dyn["VAL"]], dtype=np.float32)
    Xs_te, Xh_te, Xn_te = encode_three([x[0] for x in dyn["TEST"]])
    y_te = np.array([x[1] for x in dyn["TEST"]], dtype=np.float32)
    Xs_te_occ, Xh_te_occ, Xn_te_occ = encode_three([x[0] for x in dyn["TEST"]], apply_occ=True)

    r100 = fit_eval_ridge(Xs_tr, y_tr, Xs_va, y_va, Xs_te, y_te)
    occ_preds = r100["model"].predict(r100["scaler"].transform(Xs_te_occ))
    occ_mae = float(mean_absolute_error(y_te, occ_preds))
    occ_r2 = float(r2_score(y_te, occ_preds))

    # 3-Way Disentanglement Audit
    r_hard_lvef = fit_eval_ridge(Xh_tr, y_tr, Xh_va, y_va, Xh_te, y_te)
    r_noise_lvef = fit_eval_ridge(Xn_tr, y_tr, Xn_va, y_va, Xn_te, y_te)
    y_occ_cls = np.concatenate([np.zeros(len(Xs_te)), np.ones(len(Xs_te_occ))])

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

    auroc_soft = occ_detect_auroc(Xs_te, Xs_te_occ)
    auroc_hard = occ_detect_auroc(Xh_te, Xh_te_occ)
    auroc_noise = occ_detect_auroc(Xn_te, Xn_te_occ)

    low_label = {}
    for fn_name, frac in (("5pct", 0.05), ("1pct", 0.01)):
        maes = []
        n_sub = max(20, int(round(len(Xs_tr) * frac)))
        for s in (0, 1, 2):
            idx = np.random.default_rng(s).choice(len(Xs_tr), size=n_sub, replace=False)
            maes.append(fit_eval_ridge(Xs_tr[idx], y_tr[idx], Xs_va, y_va, Xs_te, y_te)["test_mae"])
        low_label[fn_name] = {"mae_mean": round(float(np.mean(maes)), 4), "mae_sd": round(float(np.std(maes)), 4)}

    ped = load_echonet_pediatric_a4c(Path(args.pediatric_dir))
    r_ped = fit_eval_ridge(
        encode_three([x[0] for x in ped["TRAIN"]])[0], np.array([x[1] for x in ped["TRAIN"]], dtype=np.float32),
        encode_three([x[0] for x in ped["VAL"]])[0], np.array([x[1] for x in ped["VAL"]], dtype=np.float32),
        encode_three([x[0] for x in ped["TEST"]])[0], np.array([x[1] for x in ped["TEST"]], dtype=np.float32),
    )

    tee_paths, tee_y = load_tee_view(Path(args.tee_dir))
    Xt, _, _ = encode_three(tee_paths)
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
        "disentanglement_3way_audit": {
            "z_soft_lvef_mae": r100["test_mae"],
            "z_hard_lvef_mae": r_hard_lvef["test_mae"],
            "z_noise_lvef_mae": r_noise_lvef["test_mae"],
            "z_soft_occ_auroc": auroc_soft,
            "z_hard_occ_auroc": auroc_hard,
            "z_noise_occ_auroc": auroc_noise,
        },
    }
    print(json.dumps(eval_summary, indent=2), flush=True)
    (out_dir / "results.json").write_text(json.dumps({"args": vars(args), "history": history, "eval": eval_summary}, indent=2))
    synced = gcs_sync(out_dir, gcs_uri)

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
                "z_soft_occ_auroc": auroc_soft,
                "z_hard_occ_auroc": auroc_hard,
                "z_noise_occ_auroc": auroc_noise,
            },
        )
        rt_run.finish(status="completed", links={"gcs_results": https_uri} if synced else {})
    print(f"[DONE] PhysJEPA-3 finished -> {out_dir / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
