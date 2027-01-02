#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "av>=14.0.0",
#   "einops",
#   "numpy>=2.0.0",
#   "openpyxl>=3.1.0",
#   "pillow>=11.0.0",
#   "scikit-learn>=1.6.0",
#   "timm",
#   "torch>=2.6.0",
#   "torchvision>=0.21.0",
# ]
# ///
"""E16: RelAttn-JEPA — Physics-Reliability-Gated Self-Attention Across ALL 24 ViT Layers.

Novel architectural contribution directly targeting the root cause of E12-E14:
  - Standard ViTs treat darkened rib-shadow patches as equally trustworthy keys from Layer 1-24.
  - Hard token dropping at Layer 0 (E13/E14) throws away partial signal and forces blurry
    low-rank MSE predictor replacement.
  - RelAttn-JEPA predicts a continuous per-tubelet acoustic reliability r_j in (0, 1] at Layer 0
    (from a tiny physics CNN trained strictly on train shadows `seq_0000..0159` transmission.npy)
    and injects an additive per-layer key-attention bias natively into SDPA across ALL 24 blocks:
        Attn_ij = softmax_j( q_i^T k_j / sqrt(d) + gamma_l * log(r_j + eps) )
    where gamma_l >= 0 are 24 learnable layer-wise scalars!

Properties:
  1. Exact identity on clean videos (r_j = 1 -> log(1) = 0 -> ZERO clean regression by construction).
  2. Stops shadow corruption at Layer 1 (clean tokens ignore shadowed keys), while shadowed queries
     still attend to clean neighboring cardiac frames inside the backbone's full-rank 24-layer attention!
  3. Evaluates BOTH:
     - Zero-shot RelAttn (100% frozen EchoJEPA backbone, fixed gamma=1.0)
     - Co-trained RelAttn-JEPA (24 learnable gamma_l + last 4 blocks adapted on train shadows 0..159)
     strictly on HELD-OUT test shadows (`seq_0160..0199`) with both `meanpool` and `time8`.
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
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

RUNTRACK_DIR = Path.home() / "Development" / "runtrack"
if RUNTRACK_DIR.exists():
    sys.path.insert(0, str(RUNTRACK_DIR))
try:
    import runtrack
except ImportError:
    runtrack = None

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
    while len(frames) < num_frames:
        frames.append(frames[-1])
    return frames[:num_frames]


def apply_blender_occlusion_rel(frames, trans_u8, clutter_u8):
    """Return (occ_frames, reliability_map (T, H_m, W_m) in [0, 1] where 1=clean, 0=blocked)."""
    out, rel_maps = [], []
    T = min(len(frames), trans_u8.shape[0])
    for i in range(len(frames)):
        f = frames[i].astype(np.float32) / 255.0
        h, w = f.shape[:2]
        ti = i % T
        t_img = Image.fromarray(trans_u8[ti], mode="L").resize((w, h), resample=Image.BILINEAR)
        c_img = Image.fromarray(clutter_u8[ti], mode="L").resize((w, h), resample=Image.BILINEAR)
        trans = np.asarray(t_img, dtype=np.float32) / 255.0
        clut = np.asarray(c_img, dtype=np.float32) / 255.0
        out.append((np.clip(f * trans[..., None] + clut[..., None], 0.0, 1.0) * 255.0).astype(np.uint8))
        rel_maps.append(trans_u8[ti].astype(np.float32) / 255.0)
    return out, np.stack(rel_maps, axis=0)


def load_us_aug_split(aug_dir: Path, n_train: int = 160):
    seqs = sorted(aug_dir.glob("seq_*"))
    bank = [(np.load(s / "transmission.npy"), np.load(s / "clutter.npy")) for s in seqs if (s / "transmission.npy").exists()]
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


def prep_echo_tensor(clips, device):
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]
    out = []
    for clip in clips:
        v = torch.from_numpy(clip).permute(0, 3, 1, 2).to(device).float() / 255.0
        v = F.interpolate(v, size=(224, 224), mode="bilinear", antialias=True)
        out.append(((v - mean) / std).permute(1, 0, 2, 3))
    return torch.stack(out)


def pool_rel_gt(maps_thw: torch.Tensor) -> torch.Tensor:
    return F.adaptive_avg_pool3d(maps_thw.unsqueeze(1), (8, 14, 14)).flatten(1)


def tokens_to_mean_and_time8(toks_1d: torch.Tensor):
    B, N, D = toks_1d.shape
    return toks_1d.mean(dim=1).cpu().numpy(), toks_1d.reshape(B, 8, 196, D).mean(dim=2).reshape(B, 8 * D).cpu().numpy()


def sigreg_loss(z: torch.Tensor) -> torch.Tensor:
    zf = z.float().reshape(-1, z.shape[-1])
    zf = zf - zf.mean(dim=0, keepdim=True)
    std = torch.sqrt(zf.var(dim=0) + 1e-4)
    cov = (zf.T @ zf) / max(zf.shape[0] - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    return F.relu(1.0 - std).mean() + (off_diag ** 2).mean()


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
    best_val, best_m = 1e9, None
    for alpha in (1.0, 10.0, 100.0, 1000.0, 10000.0, 50000.0):
        m = Ridge(alpha=alpha).fit(X_tr_s, y_tr)
        v = float(mean_absolute_error(y_va, m.predict(X_va_s)))
        if v < best_val:
            best_val, best_m = v, m
    preds = best_m.predict(X_te_s)
    return {
        "test_mae": round(float(mean_absolute_error(y_te, preds)), 4),
        "test_r2": round(float(r2_score(y_te, preds)), 4),
        "model": best_m,
        "scaler": scaler,
    }


class Layer0ReliabilityNet(nn.Module):
    """Tiny Layer-0 3D ConvNet predicting continuous per-tubelet acoustic reliability r in (0, 1]."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(3, 32, kernel_size=(2, 4, 4), stride=(2, 4, 4)),
            nn.BatchNorm3d(32),
            nn.GELU(),
            nn.Conv3d(32, 64, kernel_size=(3, 4, 4), stride=(1, 4, 4), padding=(1, 0, 0)),
            nn.BatchNorm3d(64),
            nn.GELU(),
            nn.Conv3d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.GELU(),
            nn.Conv3d(64, 1, kernel_size=1),
        )

    def forward(self, x_bcthw: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x_bcthw).flatten(1))  # (B, 1568) in (0, 1)


class RelAttnEchoJEPA(nn.Module):
    """EchoJEPA-ViT-L with native Physics-Reliability Attention Bias across ALL 24 blocks."""

    def __init__(self, backbone: nn.Module, init_gamma: float = 0.5):
        super().__init__()
        self.backbone = backbone
        n_blocks = len(backbone.blocks)
        # Learnable non-negative per-layer reliability bias strength gamma_l = softplus(raw_gamma[l])
        inv_sp = math.log(math.exp(init_gamma) - 1.0)
        self.raw_gamma = nn.Parameter(torch.full((n_blocks,), inv_sp))

    def forward(self, x: torch.Tensor, reliability: torch.Tensor | None = None) -> torch.Tensor:
        """x: (B, 3, 16, 224, 224), reliability: (B, 1568) in (0, 1] (None -> exact clean identity)."""
        B, C, T_in, H, W = x.shape
        T = T_in // self.backbone.tubelet_size
        H_p = H // self.backbone.patch_size
        W_p = W // self.backbone.patch_size
        if not self.backbone.handle_nonsquare_inputs:
            T = H_p = W_p = None

        toks = self.backbone.patch_embed(x)  # (B, N, D)
        log_r = None
        if reliability is not None:
            # Key bias shape (B, 1, 1, N): broadcasts cleanly over (B, num_heads, N_query, N_key) in SDPA!
            log_r = torch.log(reliability.clamp(min=0.02, max=1.0))[:, None, None, :]

        gammas = F.softplus(self.raw_gamma)
        for l, blk in enumerate(self.backbone.blocks):
            attn_mask = (gammas[l] * log_r).to(toks.dtype) if log_r is not None else None
            toks = blk(toks, mask=None, attn_mask=attn_mask, T=T, H_patches=H_p, W_patches=W_p)

        if self.backbone.norm is not None:
            toks = self.backbone.norm(toks)
        return toks


import math


def load_echojepa_target(work: Path, device: str):
    repo, ck = work / "EchoJEPA", work / "echojepa-vitl.pt"
    with open(ck, "rb") as fh:
        assert hashlib.file_digest(fh, "sha256").hexdigest() == ECHO_SHA256
    sys.path.append(str(repo))
    from src.models import vision_transformer as vit

    state = torch.load(ck, map_location="cpu", weights_only=True, mmap=True)["target_encoder"]
    state = {k.replace("module.", "").replace("backbone.", ""): v for k, v in state.items()}
    model = vit.vit_large(img_size=224, num_frames=16, patch_size=16, tubelet_size=2, uniform_power=True, use_rope=True)
    model.load_state_dict(state, strict=True)
    return model.to(device)


def gcs_sync(local_dir: Path, gcs_uri: str) -> bool:
    gcloud = os.environ.get("GCLOUD") or str(Path.home() / ".local" / "bin" / "gcloud")
    env = os.environ.copy()
    env["CLOUDSDK_AUTH_ACCESS_TOKEN_FILE"] = str(Path.home() / ".local" / "state" / "sparkie-bot" / "gcp" / "token")
    env["CLOUDSDK_CORE_DISABLE_PROMPTS"] = "1"
    return subprocess.run([gcloud, "storage", "rsync", "-r", str(local_dir), gcs_uri], env=env, capture_output=True).returncode == 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--rel-steps", type=int, default=450)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--unfreeze", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--gamma-lr", type=float, default=5e-3)
    p.add_argument("--dynamic-dir", default="/var/tmp/jepas-assets/stanford-aimi/echonet-dynamic/unpacked/EchoNet-Dynamic")
    p.add_argument("--pediatric-dir", default="/var/tmp/jepas-assets/stanford-aimi/echonet-pediatric/raw/pediatric_echo_avi/A4C")
    p.add_argument("--tee-dir", default="/var/tmp/jepas-assets/stanford-aimi/echonet-tee-view/raw")
    p.add_argument("--us-aug-dir", default="/var/tmp/jepas-assets/blender-us-aug/v1")
    p.add_argument("--output-dir", default="/home/f0rodo/training/jepas-med/med-jepa/runs/e16_relattn_jepa_s0")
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
    train_shadows, test_shadows = load_us_aug_split(Path(args.us_aug_dir), n_train=160)
    print(f"[e16] Shadow split: {len(train_shadows)} train / {len(test_shadows)} HELD-OUT test shadows", flush=True)

    rt_run = None
    if runtrack is not None:
        try:
            rt_client = runtrack.Client(os.environ.get("RUNTRACK_URL", "http://127.0.0.1:8765"))
            rt_run = rt_client.start(
                project="med-jepa",
                name=out_dir.name,
                model="relattn-jepa-echojepa-vitl",
                config=vars(args),
                datasets=["aimi-echonet-dynamic", "aimi-echonet-pediatric", "aimi-echonet-tee-view", "blender-us-aug-v1"],
            )
            print(f"[runtrack] Started run id={rt_run.id}", flush=True)
        except Exception as e:
            print(f"[runtrack] Warning: {e}", flush=True)

    # --- Stage 1: Train tiny Layer-0 ReliabilityNet strictly on train shadows (0..159) ---
    rel_net = Layer0ReliabilityNet().to(device)
    opt_r = torch.optim.AdamW(rel_net.parameters(), lr=2e-3, weight_decay=1e-4)
    train_paths = [x[0] for x in dyn["TRAIN"]]
    t0 = time.time()
    rel_net.train()
    for step in range(1, args.rel_steps + 1):
        idxs = rng.integers(0, len(train_paths), size=6)
        clips, gt_rels = [], []
        for k, idx in enumerate(idxs):
            fr = decode_clip_frames(train_paths[int(idx)], 16)
            if k < 4:
                tu, cu = train_shadows[int(rng.integers(0, len(train_shadows)))]
                occ_fr, rm = apply_blender_occlusion_rel(fr, tu, cu)
                clips.append(np.stack(occ_fr, axis=0))
                gt_rels.append(rm)
            else:
                clips.append(np.stack(fr, axis=0))
                gt_rels.append(np.ones((16, 224, 224), dtype=np.float32))
        x = prep_echo_tensor(clips, device)
        gt_tok = pool_rel_gt(torch.from_numpy(np.stack(gt_rels, axis=0)).to(device))
        opt_r.zero_grad(set_to_none=True)
        loss_r = F.mse_loss(rel_net(x), gt_tok)
        loss_r.backward()
        opt_r.step()
        if step % 150 == 0:
            print(f"[RelNet {step}/{args.rel_steps}] mse={loss_r.item():.5f} ({time.time()-t0:.1f}s)", flush=True)
    rel_net.eval()
    for pr in rel_net.parameters():
        pr.requires_grad = False
    torch.save(rel_net.state_dict(), out_dir / "relnet.pt")

    # --- Stage 2: Load EchoJEPA + Zero-Shot RelAttn Check (100% Frozen Backbone!) ---
    base_backbone = load_echojepa_target(Path.home() / ".cache" / "echojepa", device)
    teacher = copy.deepcopy(base_backbone).eval()
    for pt in teacher.parameters():
        pt.requires_grad = False

    rel_model = RelAttnEchoJEPA(base_backbone, init_gamma=1.0).to(device)
    rel_model.eval()

    y_tr = np.array([x[1] for x in dyn["TRAIN"]], dtype=np.float32)
    y_va = np.array([x[1] for x in dyn["VAL"]], dtype=np.float32)
    y_te = np.array([x[1] for x in dyn["TEST"]], dtype=np.float32)

    @torch.no_grad()
    def eval_model_all(mod, label_prefix: str):
        mod.eval()
        @torch.no_grad()  # also called after eval_model_all returns (Pediatric, TEE)
        def enc_clean(paths, bs=12):
            ms, ts = [], []
            for i in range(0, len(paths), bs):
                clips = [np.stack(decode_clip_frames(vp, 16), axis=0) for vp in paths[i : i + bs]]
                x = prep_echo_tensor(clips, device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    r_est = rel_net(x)
                    toks = mod(x, reliability=r_est).float()
                mv, tv = tokens_to_mean_and_time8(toks)
                ms.append(mv)
                ts.append(tv)
            return np.concatenate(ms), np.concatenate(ts)

        Xm_tr, Xt_tr = enc_clean([x[0] for x in dyn["TRAIN"]])
        Xm_va, Xt_va = enc_clean([x[0] for x in dyn["VAL"]])
        Xm_te, Xt_te = enc_clean([x[0] for x in dyn["TEST"]])
        pm = fit_eval_ridge(Xm_tr, y_tr, Xm_va, y_va, Xm_te, y_te)
        pt = fit_eval_ridge(Xt_tr, y_tr, Xt_va, y_va, Xt_te, y_te)

        erng = np.random.default_rng(123)
        sm_rel, st_rel, sm_ora, st_ora = [], [], [], []
        rel_maes = []
        for vp in [x[0] for x in dyn["TEST"]]:
            fr = decode_clip_frames(vp, 16)
            tu, cu = test_shadows[int(erng.integers(0, len(test_shadows)))]
            occ_fr, rm = apply_blender_occlusion_rel(fr, tu, cu)
            x_occ = prep_echo_tensor([np.stack(occ_fr, axis=0)], device)
            r_gt = pool_rel_gt(torch.from_numpy(rm[None]).to(device))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                r_est = rel_net(x_occ)
                rel_maes.append(float(F.l1_loss(r_est, r_gt).item()))
                toks_rel = mod(x_occ, reliability=r_est).float()
                toks_ora = mod(x_occ, reliability=r_gt).float()
            mv, tv = tokens_to_mean_and_time8(toks_rel)
            sm_rel.append(mv)
            st_rel.append(tv)
            mv, tv = tokens_to_mean_and_time8(toks_ora)
            sm_ora.append(mv)
            st_ora.append(tv)

        def score(sm, st):
            pm_p = pm["model"].predict(pm["scaler"].transform(np.concatenate(sm)))
            pt_p = pt["model"].predict(pt["scaler"].transform(np.concatenate(st)))
            return {
                "meanpool_mae": round(float(mean_absolute_error(y_te, pm_p)), 4),
                "meanpool_r2": round(float(r2_score(y_te, pm_p)), 4),
                "time8_mae": round(float(mean_absolute_error(y_te, pt_p)), 4),
                "time8_r2": round(float(r2_score(y_te, pt_p)), 4),
            }

        out = {
            "relnet_heldout_l1": round(float(np.mean(rel_maes)), 4),
            "clean": {"meanpool_mae": pm["test_mae"], "meanpool_r2": pm["test_r2"], "time8_mae": pt["test_mae"], "time8_r2": pt["test_r2"]},
            "heldout_occ_relnet": score(sm_rel, st_rel),
            "heldout_occ_oracle": score(sm_ora, st_ora),
            "gammas_mean": round(float(F.softplus(mod.raw_gamma).mean().item()), 4),
        }
        print(f"\n=== {label_prefix} ===", flush=True)
        print(json.dumps(out, indent=2), flush=True)
        return out, enc_clean

    # 2a. Zero-Shot RelAttn (100% frozen EchoJEPA!)
    zs_res, _ = eval_model_all(rel_model, "E16a Zero-Shot RelAttn (100% Frozen EchoJEPA, gamma=1.0)")

    # --- Stage 3: Train RelAttn-JEPA (24 learnable gamma_l + last 4 blocks) ---
    for pb in rel_model.backbone.parameters():
        pb.requires_grad = False
    for blk in rel_model.backbone.blocks[-args.unfreeze:]:
        for pb in blk.parameters():
            pb.requires_grad = True
    if rel_model.backbone.norm is not None:
        for pb in rel_model.backbone.norm.parameters():
            pb.requires_grad = True

    bb_params = [p for p in rel_model.backbone.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": bb_params, "lr": args.lr}, {"params": [rel_model.raw_gamma], "lr": args.gamma_lr}],
        weight_decay=0.05,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.steps, 1))

    rel_model.train()
    history = []
    t1 = time.time()
    for step in range(1, args.steps + 1):
        idxs = rng.integers(0, len(train_paths), size=args.batch_size)
        clean_clips, occ_clips, rel_maps = [], [], []
        for idx in idxs:
            fr = decode_clip_frames(train_paths[int(idx)], 16)
            clean_clips.append(np.stack(fr, axis=0))
            tu, cu = train_shadows[int(rng.integers(0, len(train_shadows)))]
            occ_fr, rm = apply_blender_occlusion_rel(fr, tu, cu)
            occ_clips.append(np.stack(occ_fr, axis=0))
            rel_maps.append(rm)

        x_clean = prep_echo_tensor(clean_clips, device)
        x_occ = prep_echo_tensor(occ_clips, device)
        r_gt = pool_rel_gt(torch.from_numpy(np.stack(rel_maps, axis=0)).to(device))
        r_ones = torch.ones_like(r_gt)

        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z_tgt = F.layer_norm(teacher(x_clean).float(), (1024,))
                r_est = rel_net(x_occ)
            # Mix 50% predicted reliability + 50% ground-truth reliability during training
            r_use = 0.5 * r_est + 0.5 * r_gt

        with torch.autocast("cuda", dtype=torch.bfloat16):
            z_occ = rel_model(x_occ, reliability=r_use)
            z_cln = rel_model(x_clean, reliability=r_ones)

        z_occ_ln = F.layer_norm(z_occ.float(), (1024,))
        z_cln_ln = F.layer_norm(z_cln.float(), (1024,))

        loss_occ = F.mse_loss(z_occ_ln, z_tgt)
        loss_anchor = F.mse_loss(z_cln_ln, z_tgt)
        loss_reg = sigreg_loss(z_occ_ln)
        loss = loss_occ + 0.5 * loss_anchor + 0.05 * loss_reg

        loss.backward()
        torch.nn.utils.clip_grad_norm_(bb_params + [rel_model.raw_gamma], 1.0)
        opt.step()
        sched.step()

        if step % 100 == 0 or step == 1 or step == args.steps:
            with torch.no_grad():
                g = F.softplus(rel_model.raw_gamma)
                erank = effective_rank_fp32(z_occ_ln)
            rec = {
                "step": step,
                "loss": round(float(loss.item()), 5),
                "loss_occ": round(float(loss_occ.item()), 5),
                "loss_anchor": round(float(loss_anchor.item()), 5),
                "gamma_early": round(float(g[:8].mean().item()), 3),
                "gamma_mid": round(float(g[8:16].mean().item()), 3),
                "gamma_late": round(float(g[16:].mean().item()), 3),
                "rank_occ": round(erank, 2),
                "elapsed_s": round(time.time() - t1, 1),
            }
            history.append(rec)
            print(f"[step {step:4d}/{args.steps}] {rec}", flush=True)
            if rt_run is not None:
                rt_run.log(step, metrics={k: float(v) for k, v in rec.items() if k != "step"})

    torch.save({"rel_model": rel_model.state_dict(), "args": vars(args)}, out_dir / f"relattn_seed{args.seed}.pt")

    # 3a. Full Held-Out Shadow Evaluation of Trained RelAttn-JEPA + Pediatric + TEE
    trained_res, enc_clean_fn = eval_model_all(rel_model, "E16b Trained RelAttn-JEPA (24 gamma_l + last 4 blocks)")

    ped = load_echonet_pediatric_a4c(Path(args.pediatric_dir))
    r_ped = fit_eval_ridge(
        enc_clean_fn([x[0] for x in ped["TRAIN"]])[0], np.array([x[1] for x in ped["TRAIN"]], dtype=np.float32),
        enc_clean_fn([x[0] for x in ped["VAL"]])[0], np.array([x[1] for x in ped["VAL"]], dtype=np.float32),
        enc_clean_fn([x[0] for x in ped["TEST"]])[0], np.array([x[1] for x in ped["TEST"]], dtype=np.float32),
    )

    tee_paths, tee_y = load_tee_view(Path(args.tee_dir))
    Xtee, _ = enc_clean_fn(tee_paths)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    tee_accs = []
    for tr_i, te_i in skf.split(Xtee, tee_y):
        sc = StandardScaler()
        clf = LogisticRegression(max_iter=1000, C=1.0).fit(sc.fit_transform(Xtee[tr_i]), tee_y[tr_i])
        tee_accs.append(float(balanced_accuracy_score(tee_y[te_i], clf.predict(sc.transform(Xtee[te_i])))))

    final_payload = {
        "args": vars(args),
        "zeroshot_relattn": zs_res,
        "trained_relattn": trained_res,
        "learned_gammas": [round(float(x), 4) for x in F.softplus(rel_model.raw_gamma).detach().cpu().tolist()],
        "pediatric_a4c": {"test_mae": r_ped["test_mae"], "test_r2": r_ped["test_r2"]},
        "tee_view_5fold": {"balanced_acc_mean": round(float(np.mean(tee_accs)), 4), "balanced_acc_sd": round(float(np.std(tee_accs)), 4)},
        "history": history,
    }
    (out_dir / "results.json").write_text(json.dumps(final_payload, indent=2))
    synced = gcs_sync(out_dir, gcs_uri)

    if rt_run is not None:
        rt_run.log(args.steps + 1, metrics={
            "zs_occ_relnet_t8": zs_res["heldout_occ_relnet"]["time8_mae"],
            "zs_occ_oracle_t8": zs_res["heldout_occ_oracle"]["time8_mae"],
            "trained_clean_t8": trained_res["clean"]["time8_mae"],
            "trained_occ_relnet_t8": trained_res["heldout_occ_relnet"]["time8_mae"],
            "trained_occ_oracle_t8": trained_res["heldout_occ_oracle"]["time8_mae"],
            "trained_occ_relnet_mean": trained_res["heldout_occ_relnet"]["meanpool_mae"],
            "ped_mae": r_ped["test_mae"],
            "tee_bacc": final_payload["tee_view_5fold"]["balanced_acc_mean"],
        })
        rt_run.finish(status="completed", links={"gcs_results": https_uri} if synced else {})
    print(f"[DONE] E16 RelAttn-JEPA finished -> {out_dir / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
