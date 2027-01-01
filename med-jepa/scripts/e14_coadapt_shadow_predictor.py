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
"""E14: Co-Adapted Layer-0 Shadow-Drop + Native JEPA Predictor Inpainting.

Novel test-time occlusion inpainting architecture combining the wins of E10a and E13 while
fixing both E13's time8 scale mismatch and E13b's encoder/predictor mismatch:
  1. Uses EchoJEPA's true paired `encoder` (ctx_enc) + 12-layer `predictor`, anchored to frozen
     `target_encoder` in aligned per-token LayerNorm space.
  2. Co-adapts the last 4 blocks of `ctx_enc` AND the last 4 blocks + projection of `predictor`
     strictly on EchoNet-Dynamic TRAIN + train shadows (`seq_0000..0159`):
       - Layer-0 Shadow-Drop removes shadowed tubelets BEFORE Block 0.
       - `loss_inpaint`: MSE(LN(predictor(z_ctx, idx_keep, idx_drop)), LN(tgt_enc(x_clean)[idx_drop]))
       - `loss_ctx`:     MSE(LN(z_ctx), LN(tgt_enc(x_clean)[idx_keep]))  (aligns ctx & pred spaces!)
       - `loss_anchor`:  MSE(LN(ctx_enc(x_clean)), LN(tgt_enc(x_clean))) (zero clean regression!)
       - `loss_sigreg`:  SIGReg(z_pred) (prevents rank collapse)
  3. Evaluates strictly on HELD-OUT test shadows (`seq_0160..0199`) with BOTH `meanpool` and
     8-step `time8` readout, plus held-out Pediatric A4C and 8-class TEE-View (`manifest.xlsx`).
"""

import argparse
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


def apply_blender_occlusion_spatial(frames, trans_u8, clutter_u8):
    out, hard_maps = [], []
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
        hard_maps.append(1.0 - trans_u8[ti].astype(np.float32) / 255.0)
    return out, np.stack(hard_maps, axis=0)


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


def pool_shadow_gt(maps_thw: torch.Tensor) -> torch.Tensor:
    return F.adaptive_avg_pool3d(maps_thw.unsqueeze(1), (8, 14, 14)).flatten(1)


def tokens_to_mean_and_time8(toks_1d: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    B, N, D = toks_1d.shape
    mean_v = toks_1d.mean(dim=1).cpu().numpy()
    t8 = toks_1d.reshape(B, 8, 196, D).mean(dim=2).reshape(B, 8 * D).cpu().numpy()
    return mean_v, t8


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


class Layer0ShadowNet(nn.Module):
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
        return self.net(x_bcthw).flatten(1)


def load_echojepa_all(work: Path, device: str):
    repo, ck = work / "EchoJEPA", work / "echojepa-vitl.pt"
    with open(ck, "rb") as fh:
        assert hashlib.file_digest(fh, "sha256").hexdigest() == ECHO_SHA256
    sys.path.append(str(repo))
    from src.models import predictor as pred_mod
    from src.models import vision_transformer as vit

    state_all = torch.load(ck, map_location="cpu", weights_only=True, mmap=True)
    clean_sd = lambda d: {k.replace("module.", "").replace("backbone.", ""): v for k, v in d.items()}

    ctx_enc = vit.vit_large(img_size=224, num_frames=16, patch_size=16, tubelet_size=2, uniform_power=True, use_rope=True)
    ctx_enc.load_state_dict(clean_sd(state_all["encoder"]), strict=True)
    ctx_enc = ctx_enc.to(device)

    tgt_enc = vit.vit_large(img_size=224, num_frames=16, patch_size=16, tubelet_size=2, uniform_power=True, use_rope=True)
    tgt_enc.load_state_dict(clean_sd(state_all["target_encoder"]), strict=True)
    tgt_enc = tgt_enc.to(device).eval()

    prd_sd = clean_sd(state_all["predictor"])
    n_mask_toks = sum(1 for k in prd_sd if k.startswith("mask_tokens."))
    predictor = pred_mod.vit_predictor(
        img_size=(224, 224), patch_size=16, num_frames=16, tubelet_size=2,
        embed_dim=1024, predictor_embed_dim=384, depth=12, num_heads=12,
        uniform_power=True, use_mask_tokens=True, num_mask_tokens=n_mask_toks, use_rope=True,
    )
    predictor.load_state_dict(prd_sd, strict=True)
    predictor = predictor.to(device)
    return ctx_enc, tgt_enc, predictor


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
    p.add_argument("--shadow-steps", type=int, default=450)
    p.add_argument("--shadow-thresh", type=float, default=0.35)
    p.add_argument("--max-drop-frac", type=float, default=0.45)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--unfreeze-enc", type=int, default=4)
    p.add_argument("--unfreeze-pred", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--dynamic-dir", default="/var/tmp/jepas-assets/stanford-aimi/echonet-dynamic/unpacked/EchoNet-Dynamic")
    p.add_argument("--pediatric-dir", default="/var/tmp/jepas-assets/stanford-aimi/echonet-pediatric/raw/pediatric_echo_avi/A4C")
    p.add_argument("--tee-dir", default="/var/tmp/jepas-assets/stanford-aimi/echonet-tee-view/raw")
    p.add_argument("--us-aug-dir", default="/var/tmp/jepas-assets/blender-us-aug/v1")
    p.add_argument("--output-dir", default="/home/f0rodo/training/jepas-med/med-jepa/runs/e14_coadapt_shadow_predictor_s0")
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
    print(f"[e14] Shadow split: {len(train_shadows)} train / {len(test_shadows)} HELD-OUT test shadows", flush=True)

    rt_run = None
    if runtrack is not None:
        try:
            rt_client = runtrack.Client(os.environ.get("RUNTRACK_URL", "http://127.0.0.1:8765"))
            rt_run = rt_client.start(
                project="med-jepa",
                name=out_dir.name,
                model="echojepa-coadapt-ctx+predictor-shadow-drop",
                config=vars(args),
                datasets=["aimi-echonet-dynamic", "aimi-echonet-pediatric", "aimi-echonet-tee-view", "blender-us-aug-v1"],
            )
            print(f"[runtrack] Started run id={rt_run.id}", flush=True)
        except Exception as e:
            print(f"[runtrack] Warning: {e}", flush=True)

    # --- Stage 1: Train Layer-0 ShadowNet strictly on train_shadows (0..159) ---
    shadow_net = Layer0ShadowNet().to(device)
    opt_sn = torch.optim.AdamW(shadow_net.parameters(), lr=2e-3, weight_decay=1e-4)
    train_paths = [x[0] for x in dyn["TRAIN"]]
    t0 = time.time()
    shadow_net.train()
    for step in range(1, args.shadow_steps + 1):
        idxs = rng.integers(0, len(train_paths), size=6)
        clips, gt_maps = [], []
        for k, idx in enumerate(idxs):
            fr = decode_clip_frames(train_paths[int(idx)], 16)
            if k < 4:
                tu, cu = train_shadows[int(rng.integers(0, len(train_shadows)))]
                occ_fr, hm = apply_blender_occlusion_spatial(fr, tu, cu)
                clips.append(np.stack(occ_fr, axis=0))
                gt_maps.append(hm)
            else:
                clips.append(np.stack(fr, axis=0))
                gt_maps.append(np.zeros((16, 224, 224), dtype=np.float32))
        x = prep_echo_tensor(clips, device)
        gt_bin = (pool_shadow_gt(torch.from_numpy(np.stack(gt_maps, axis=0)).to(device)) > 0.25).float()
        opt_sn.zero_grad(set_to_none=True)
        loss_sn = F.binary_cross_entropy_with_logits(shadow_net(x), gt_bin)
        loss_sn.backward()
        opt_sn.step()
        if step % 150 == 0:
            print(f"[ShadowNet {step}/{args.shadow_steps}] bce={loss_sn.item():.4f} ({time.time()-t0:.1f}s)", flush=True)
    shadow_net.eval()
    torch.save(shadow_net.state_dict(), out_dir / "shadownet.pt")

    # --- Stage 2: Co-Adapt ctx_enc (last 4 blocks) + predictor (last 4 blocks + proj) ---
    ctx_enc, tgt_enc, predictor = load_echojepa_all(Path.home() / ".cache" / "echojepa", device)
    for pt in tgt_enc.parameters():
        pt.requires_grad = False
    for pe in ctx_enc.parameters():
        pe.requires_grad = False
    for blk in ctx_enc.blocks[-args.unfreeze_enc:]:
        for pe in blk.parameters():
            pe.requires_grad = True
    if ctx_enc.norm is not None:
        for pe in ctx_enc.norm.parameters():
            pe.requires_grad = True

    for pp in predictor.parameters():
        pp.requires_grad = False
    for blk in predictor.predictor_blocks[-args.unfreeze_pred:]:
        for pp in blk.parameters():
            pp.requires_grad = True
    for attr in ("predictor_norm", "predictor_proj"):
        if hasattr(predictor, attr) and getattr(predictor, attr) is not None:
            for pp in getattr(predictor, attr).parameters():
                pp.requires_grad = True

    params = [p for p in ctx_enc.parameters() if p.requires_grad] + [p for p in predictor.parameters() if p.requires_grad]
    print(f"[e14] Co-adapting ctx_enc + predictor | trainable params={sum(x.numel() for x in params)/1e6:.2f}M", flush=True)

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.steps, 1))

    ctx_enc.train()
    predictor.train()
    history = []
    t1 = time.time()

    for step in range(1, args.steps + 1):
        idxs = rng.integers(0, len(train_paths), size=args.batch_size)
        clean_clips, occ_clips, h_maps = [], [], []
        for idx in idxs:
            fr = decode_clip_frames(train_paths[int(idx)], 16)
            clean_clips.append(np.stack(fr, axis=0))
            tu, cu = train_shadows[int(rng.integers(0, len(train_shadows)))]
            occ_fr, hm = apply_blender_occlusion_spatial(fr, tu, cu)
            occ_clips.append(np.stack(occ_fr, axis=0))
            h_maps.append(hm)

        x_clean = prep_echo_tensor(clean_clips, device)
        x_occ = prep_echo_tensor(occ_clips, device)
        gt_tok = pool_shadow_gt(torch.from_numpy(np.stack(h_maps, axis=0)).to(device))  # (B, 1568)

        # Pick uniform n_drop across batch for clean batched masking (25%..45% most-shadowed tokens)
        n_drop = int(np.clip(int((gt_tok > 0.25).float().sum(dim=1).mean().item()), 128, int(1568 * args.max_drop_frac)))
        order = torch.argsort(gt_tok, dim=1, descending=True)
        idx_drop = torch.sort(order[:, :n_drop], dim=1).values      # (B, n_drop)
        idx_keep = torch.sort(order[:, n_drop:], dim=1).values      # (B, n_keep)

        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z_tgt = F.layer_norm(tgt_enc(x_clean).float(), (1024,))

        with torch.autocast("cuda", dtype=torch.bfloat16):
            # Layer-0 Shadow-Drop + Co-Adapted Predictor Inpainting!
            z_ctx = ctx_enc(x_occ, masks=idx_keep)
            z_pred = predictor(z_ctx, masks_x=idx_keep, masks_y=idx_drop)
            # Clean anchor through ctx_enc (no drop)
            z_cln = ctx_enc(x_clean)

        z_ctx_ln = F.layer_norm(z_ctx.float(), (1024,))
        z_pred_ln = F.layer_norm(z_pred.float(), (1024,))
        z_cln_ln = F.layer_norm(z_cln.float(), (1024,))

        tgt_keep = torch.gather(z_tgt, 1, idx_keep.unsqueeze(-1).expand(-1, -1, 1024))
        tgt_drop = torch.gather(z_tgt, 1, idx_drop.unsqueeze(-1).expand(-1, -1, 1024))

        loss_inpaint = F.mse_loss(z_pred_ln, tgt_drop)
        loss_ctx = F.mse_loss(z_ctx_ln, tgt_keep)
        loss_anchor = F.mse_loss(z_cln_ln, z_tgt)
        loss_reg = sigreg_loss(z_pred_ln)

        loss = loss_inpaint + 0.5 * loss_ctx + 0.5 * loss_anchor + 0.05 * loss_reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()

        if step % 100 == 0 or step == 1 or step == args.steps:
            with torch.no_grad():
                cos_inp = float(F.cosine_similarity(z_pred_ln, tgt_drop, dim=-1).mean().item())
                cos_ctx = float(F.cosine_similarity(z_ctx_ln, tgt_keep, dim=-1).mean().item())
                erank = effective_rank_fp32(z_pred_ln)
            rec = {
                "step": step,
                "loss": round(float(loss.item()), 5),
                "loss_inpaint": round(float(loss_inpaint.item()), 5),
                "loss_ctx": round(float(loss_ctx.item()), 5),
                "loss_anchor": round(float(loss_anchor.item()), 5),
                "cos_inpaint": round(cos_inp, 5),
                "cos_ctx": round(cos_ctx, 5),
                "rank_pred": round(erank, 2),
                "elapsed_s": round(time.time() - t1, 1),
            }
            history.append(rec)
            print(f"[step {step:4d}/{args.steps}] {rec}", flush=True)
            if rt_run is not None:
                rt_run.log(step, metrics={k: float(v) for k, v in rec.items() if k != "step"})

    torch.save(
        {"ctx_enc": ctx_enc.state_dict(), "predictor": predictor.state_dict(), "args": vars(args)},
        out_dir / f"coadapt_seed{args.seed}.pt",
    )

    # --- Stage 3: Full Strictly Held-Out Shadow Evaluation (meanpool + time8 + Pediatric + TEE) ---
    ctx_enc.eval()
    predictor.eval()
    print("\n=== Running E14 Strictly Held-Out Shadow Gate (seq_0160..0199) ===", flush=True)

    @torch.no_grad()
    def enc_clean(paths, bs=12):
        ms, ts = [], []
        for i in range(0, len(paths), bs):
            clips = [np.stack(decode_clip_frames(vp, 16), axis=0) for vp in paths[i : i + bs]]
            x = prep_echo_tensor(clips, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                toks = F.layer_norm(ctx_enc(x).float(), (1024,))
            mv, tv = tokens_to_mean_and_time8(toks)
            ms.append(mv)
            ts.append(tv)
        return np.concatenate(ms), np.concatenate(ts)

    Xm_tr, Xt_tr = enc_clean([x[0] for x in dyn["TRAIN"]])
    y_tr = np.array([x[1] for x in dyn["TRAIN"]], dtype=np.float32)
    Xm_va, Xt_va = enc_clean([x[0] for x in dyn["VAL"]])
    y_va = np.array([x[1] for x in dyn["VAL"]], dtype=np.float32)
    Xm_te, Xt_te = enc_clean([x[0] for x in dyn["TEST"]])
    y_te = np.array([x[1] for x in dyn["TEST"]], dtype=np.float32)

    probe_m = fit_eval_ridge(Xm_tr, y_tr, Xm_va, y_va, Xm_te, y_te)
    probe_t = fit_eval_ridge(Xt_tr, y_tr, Xt_va, y_va, Xt_te, y_te)

    # Low-label (5% & 1%)
    low_label = {}
    for fn_name, frac in (("5pct", 0.05), ("1pct", 0.01)):
        maes = []
        n_sub = max(20, int(round(len(Xm_tr) * frac)))
        for s in (0, 1, 2):
            idx = np.random.default_rng(s).choice(len(Xm_tr), size=n_sub, replace=False)
            maes.append(fit_eval_ridge(Xm_tr[idx], y_tr[idx], Xm_va, y_va, Xm_te, y_te)["test_mae"])
        low_label[fn_name] = {"mae_mean": round(float(np.mean(maes)), 4), "mae_sd": round(float(np.std(maes)), 4)}

    # Evaluate 3 occluded arms on strictly held-out shadows (seq_0160..0199)
    erng = np.random.default_rng(123)
    arms = ["coadapt_no_drop", "coadapt_shadownet_drop_pred", "coadapt_oracle_drop_pred"]
    sm, st_map = {a: [] for a in arms}, {a: [] for a in arms}
    sn_aucs, sn_drop, sn_fp = [], [], []

    with torch.no_grad():
        for vp in [x[0] for x in dyn["TEST"]]:
            fr = decode_clip_frames(vp, 16)
            tu, cu = test_shadows[int(erng.integers(0, len(test_shadows)))]
            occ_fr, hm = apply_blender_occlusion_spatial(fr, tu, cu)
            x_occ = prep_echo_tensor([np.stack(occ_fr, axis=0)], device)
            x_cln = prep_echo_tensor([np.stack(fr, axis=0)], device)

            p_occ = torch.sigmoid(shadow_net(x_occ))[0]
            p_cln = torch.sigmoid(shadow_net(x_cln))[0]
            sn_fp.append(float((p_cln > args.shadow_thresh).float().mean().item()))
            sn_drop.append(float((p_occ > args.shadow_thresh).float().mean().item()))
            gt_tok = pool_shadow_gt(torch.from_numpy(hm[None]).to(device))[0]
            gt_bin = (gt_tok > 0.25).cpu().numpy()
            if 10 < gt_bin.sum() < 1558:
                sn_aucs.append(float(roc_auc_score(gt_bin, p_occ.cpu().numpy())))

            def run_drop(score_vec):
                n_drop = min(int((score_vec > args.shadow_thresh).sum().item()), int(1568 * args.max_drop_frac))
                if n_drop < 8:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        toks = F.layer_norm(ctx_enc(x_occ).float(), (1024,))
                    return tokens_to_mean_and_time8(toks)
                order = torch.argsort(score_vec, descending=True)
                idx_drop = torch.sort(order[:n_drop]).values.unsqueeze(0)
                idx_keep = torch.sort(order[n_drop:]).values.unsqueeze(0)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z_ctx = ctx_enc(x_occ, masks=idx_keep)
                    z_pred = predictor(z_ctx, masks_x=idx_keep, masks_y=idx_drop)
                full = torch.zeros((1, 1568, 1024), device=device, dtype=torch.float32)
                full.scatter_(1, idx_keep.unsqueeze(-1).expand(-1, -1, 1024), F.layer_norm(z_ctx.float(), (1024,)))
                full.scatter_(1, idx_drop.unsqueeze(-1).expand(-1, -1, 1024), F.layer_norm(z_pred.float(), (1024,)))
                return tokens_to_mean_and_time8(full)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                toks_nd = F.layer_norm(ctx_enc(x_occ).float(), (1024,))
            mv, tv = tokens_to_mean_and_time8(toks_nd)
            sm["coadapt_no_drop"].append(mv)
            st_map["coadapt_no_drop"].append(tv)

            mv, tv = run_drop(p_occ)
            sm["coadapt_shadownet_drop_pred"].append(mv)
            st_map["coadapt_shadownet_drop_pred"].append(tv)

            mv, tv = run_drop(gt_tok)
            sm["coadapt_oracle_drop_pred"].append(mv)
            st_map["coadapt_oracle_drop_pred"].append(tv)

    # Pediatric & TEE
    ped = load_echonet_pediatric_a4c(Path(args.pediatric_dir))
    r_ped = fit_eval_ridge(
        enc_clean([x[0] for x in ped["TRAIN"]])[0], np.array([x[1] for x in ped["TRAIN"]], dtype=np.float32),
        enc_clean([x[0] for x in ped["VAL"]])[0], np.array([x[1] for x in ped["VAL"]], dtype=np.float32),
        enc_clean([x[0] for x in ped["TEST"]])[0], np.array([x[1] for x in ped["TEST"]], dtype=np.float32),
    )

    tee_paths, tee_y = load_tee_view(Path(args.tee_dir))
    Xtee, _ = enc_clean(tee_paths)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    tee_accs = []
    for tr_i, te_i in skf.split(Xtee, tee_y):
        sc = StandardScaler()
        clf = LogisticRegression(max_iter=1000, C=1.0).fit(sc.fit_transform(Xtee[tr_i]), tee_y[tr_i])
        tee_accs.append(float(balanced_accuracy_score(tee_y[te_i], clf.predict(sc.transform(Xtee[te_i])))))

    eval_res = {
        "shadownet_heldout_auroc": round(float(np.mean(sn_aucs)), 4),
        "shadownet_occ_drop_frac": round(float(np.mean(sn_drop)), 4),
        "shadownet_clean_fp_frac": round(float(np.mean(sn_fp)), 4),
        "clean": {
            "meanpool_mae": probe_m["test_mae"],
            "meanpool_r2": probe_m["test_r2"],
            "time8_mae": probe_t["test_mae"],
            "time8_r2": probe_t["test_r2"],
            "low_label": low_label,
        },
        "heldout_occ_arms": {},
        "pediatric_a4c": {"test_mae": r_ped["test_mae"], "test_r2": r_ped["test_r2"]},
        "tee_view_5fold": {"balanced_acc_mean": round(float(np.mean(tee_accs)), 4), "balanced_acc_sd": round(float(np.std(tee_accs)), 4)},
    }
    for a in arms:
        pm = probe_m["model"].predict(probe_m["scaler"].transform(np.concatenate(sm[a])))
        pt = probe_t["model"].predict(probe_t["scaler"].transform(np.concatenate(st_map[a])))
        eval_res["heldout_occ_arms"][a] = {
            "meanpool_mae": round(float(mean_absolute_error(y_te, pm)), 4),
            "meanpool_r2": round(float(r2_score(y_te, pm)), 4),
            "time8_mae": round(float(mean_absolute_error(y_te, pt)), 4),
            "time8_r2": round(float(r2_score(y_te, pt)), 4),
        }

    print(json.dumps(eval_res, indent=2), flush=True)
    (out_dir / "results.json").write_text(json.dumps({"args": vars(args), "history": history, "eval": eval_res}, indent=2))
    synced = gcs_sync(out_dir, gcs_uri)
    if rt_run is not None:
        rt_run.log(args.steps + 1, metrics={
            "clean_mean_mae": probe_m["test_mae"],
            "clean_time8_mae": probe_t["test_mae"],
            "nodrop_occ_t8": eval_res["heldout_occ_arms"]["coadapt_no_drop"]["time8_mae"],
            "shadownet_occ_t8": eval_res["heldout_occ_arms"]["coadapt_shadownet_drop_pred"]["time8_mae"],
            "oracle_occ_t8": eval_res["heldout_occ_arms"]["coadapt_oracle_drop_pred"]["time8_mae"],
            "shadownet_occ_mean": eval_res["heldout_occ_arms"]["coadapt_shadownet_drop_pred"]["meanpool_mae"],
            "oracle_occ_mean": eval_res["heldout_occ_arms"]["coadapt_oracle_drop_pred"]["meanpool_mae"],
            "ped_mae": r_ped["test_mae"],
            "tee_bacc": eval_res["tee_view_5fold"]["balanced_acc_mean"],
        })
        rt_run.finish(status="completed", links={"gcs_results": https_uri} if synced else {})
    print(f"[DONE] E14 finished -> {out_dir / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
