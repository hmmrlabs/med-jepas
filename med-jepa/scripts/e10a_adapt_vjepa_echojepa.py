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
"""E10a: Occlusion-Invariant Adaptation of EchoJEPA-ViT-L / V-JEPA 2 ViT-L with Blender US Shadows.

Motivation (from e9b/e9d/e9e Runtrack findings):
  - Frozen EchoJEPA-ViT-L achieves 5.29 clean EchoNet-Dynamic MAE (5.17 with time readout),
    beating V-JEPA 2 ViT-L (5.82) by 0.53 MAE.
  - Yet under Blender acoustic shadowing (blender-us-aug/v1), EchoJEPA degrades +1.73 MAE
    (5.29 -> 7.02), losing to V-JEPA 2 ViT-L (6.65) and V-JEPA 2 ViT-g (6.36).

Method:
  Unfreeze the last K transformer blocks of EchoJEPA-ViT-L (or V-JEPA 2 ViT-L) and train with
  paired occlusion-invariant latent distillation + clean anchor + SIGReg:
      L = MSE(LN(student(occluded)), LN(teacher(clean)))
        + anchor_w * MSE(LN(student(clean)), LN(teacher(clean)))
        + sigreg_w * SIGReg(student(occluded))
  where `teacher` is the frozen pretrained model and `occluded` applies either:
    - `--aug blender`: physically ray-cast acoustic shadow cones & air-gap dropouts (blender-us-aug/v1)
    - `--aug cutout` : mandatory dumb rectangular cutout control

Evaluates strictly with `meanpool` (no untouched pooling head) on:
  - Clean EchoNet-Dynamic (100%, 5% x 3 seeds, 1% x 3 seeds)
  - Blender-occluded EchoNet-Dynamic TEST (measures occlusion degradation recovery)
  - Held-out EchoNet-Pediatric A4C LVEF & EchoNet-TEE-View (manifest.xlsx Standard Imaging Plane)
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
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error, r2_score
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
    h, w = frames[0].shape[:2]
    area_frac = float(rng.uniform(0.20, 0.40))
    ch, cw = int(h * math.sqrt(area_frac)), int(w * math.sqrt(area_frac))
    y0 = int(rng.integers(0, max(1, h - ch)))
    x0 = int(rng.integers(0, max(1, w - cw)))
    out = []
    for f in frames:
        fc = f.copy()
        fc[y0 : y0 + ch, x0 : x0 + cw] = 0
        out.append(fc)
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


# EchoJEPA-L is not on Hugging Face: the authors' code and checkpoint, pinned as in E9b.
ECHO = "bowang-lab/echojepa-vitl-mimic"
ECHO_CODE = "77208e1a8521c0e82f79579eebe4b22f46c5ccbd"
ECHO_FILE_ID = "1T_ubAMpDMEByH7V6TJu9iT5Yf9IxlDBB"  # vitl-vmix22m-pt220-c55.pt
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
    """Return (model, prep); prep turns (T, H, W, 3) uint8 clips into the model's input."""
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
            return torch.stack(out)  # B, C, T, H, W

        return model, prep

    processor = AutoVideoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id, dtype=torch.bfloat16).to(device)

    def prep(clips):
        px = processor(clips, return_tensors="pt")["pixel_values_videos"]
        return px.to(device, dtype=torch.bfloat16)

    return model, prep


def get_encoder_layers(model):
    if hasattr(model, "blocks"):  # EchoJEPA
        return model.blocks
    for path in (
        ("encoder", "layer"),
        ("encoder", "layers"),
        ("vision_model", "encoder", "layers"),
    ):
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
    if hasattr(model, "blocks"):  # EchoJEPA: float32 weights, bfloat16 autocast as in E9b
        with torch.autocast(pixel_values_videos.device.type, dtype=torch.bfloat16):
            return model(pixel_values_videos)
    if hasattr(model, "get_vision_features"):
        out = model.get_vision_features(pixel_values_videos=pixel_values_videos)
        if hasattr(out, "last_hidden_state"):
            return out.last_hidden_state
        return out
    out = model(pixel_values_videos=pixel_values_videos)
    return out.last_hidden_state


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
    if not Path(gcloud).exists():  # Sparkie job containers have no GCS login
        print("[gcs] no gcloud here; not uploaded", flush=True)
        return False
    env = os.environ.copy()
    env["CLOUDSDK_AUTH_ACCESS_TOKEN_FILE"] = token_file
    env["CLOUDSDK_CORE_DISABLE_PROMPTS"] = "1"
    cmd = [gcloud, "storage", "rsync", "-r", str(local_dir), gcs_uri]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"[gcs] WARNING rsync failed: {res.stderr.strip()}", flush=True)
    else:
        print(f"[gcs] Synced {local_dir} -> {gcs_uri}", flush=True)
    return res.returncode == 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", default="bowang-lab/echojepa-vitl-mimic")
    p.add_argument("--aug", choices=["blender", "cutout"], default="blender")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--unfreeze", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--anchor-w", type=float, default=0.5)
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

    student, prep_batch = load_encoder(args.model_id, device)
    teacher = copy.deepcopy(student).eval()
    for pt in teacher.parameters():
        pt.requires_grad = False

    # Freeze all student params except last `unfreeze` blocks + final norm
    for ps in student.parameters():
        ps.requires_grad = False
    layers = get_encoder_layers(student)
    for blk in layers[-args.unfreeze:]:
        for ps in blk.parameters():
            ps.requires_grad = True
    params = [ps for ps in student.parameters() if ps.requires_grad]
    print(f"[e10a] Loaded {args.model_id} | trainable params={sum(x.numel() for x in params)/1e6:.2f}M", flush=True)

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.steps, 1))

    rt_run = None
    if runtrack is not None:
        try:
            rt_client = runtrack.Client(os.environ.get("RUNTRACK_URL", "http://127.0.0.1:8765"))
            rt_run = rt_client.start(
                project="med-jepa",
                name=out_dir.name,
                model=f"{args.model_id.split('/')[-1]}-occ-{args.aug}",
                config=vars(args),
                datasets=["aimi-echonet-dynamic", "aimi-echonet-pediatric", "aimi-echonet-tee-view", "blender-us-aug-v1"],
            )
            print(f"[runtrack] Started run id={rt_run.id}", flush=True)
        except Exception as e:
            print(f"[runtrack] Warning: {e}", flush=True)

    train_paths = [x[0] for x in dyn["TRAIN"]]
    t0 = time.time()
    history = []

    student.train()
    for step in range(1, args.steps + 1):
        idxs = rng.integers(0, len(train_paths), size=args.batch_size)
        clean_clips, occ_clips = [], []
        for idx in idxs:
            fr = decode_clip_frames(train_paths[int(idx)], num_frames=args.frames)
            clean_clips.append(np.stack(fr, axis=0))
            if args.aug == "blender":
                tu, cu = aug_bank[int(rng.integers(0, len(aug_bank)))]
                occ_clips.append(np.stack(apply_blender_occlusion(fr, tu, cu), axis=0))
            else:
                occ_clips.append(np.stack(apply_random_cutout(fr, rng), axis=0))

        x_clean = prep_batch(clean_clips)
        x_occ = prep_batch(occ_clips)

        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            z_tgt = forward_video_tokens(teacher, x_clean)
        z_occ = forward_video_tokens(student, x_occ)
        z_cln = forward_video_tokens(student, x_clean)

        D = z_tgt.shape[-1]
        loss_occ = F.mse_loss(F.layer_norm(z_occ.float(), (D,)), F.layer_norm(z_tgt.float(), (D,)))
        loss_anchor = F.mse_loss(F.layer_norm(z_cln.float(), (D,)), F.layer_norm(z_tgt.float(), (D,)))
        loss_reg = sigreg_loss(z_occ)
        loss = loss_occ + args.anchor_w * loss_anchor + args.sigreg_w * loss_reg

        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()

        if step % 100 == 0 or step == 1 or step == args.steps:
            with torch.no_grad():
                cos_clean = float(F.cosine_similarity(z_cln.float(), z_tgt.float(), dim=-1).mean().item())
                cos_occ = float(F.cosine_similarity(z_occ.float(), z_tgt.float(), dim=-1).mean().item())
                erank = effective_rank_fp32(z_occ)
            rec = {
                "step": step,
                "loss": round(float(loss.item()), 5),
                "loss_occ": round(float(loss_occ.item()), 5),
                "loss_anchor": round(float(loss_anchor.item()), 5),
                "cos_clean_to_init": round(cos_clean, 5),
                "cos_occ_to_clean": round(cos_occ, 5),
                "rank_residual": round(erank, 2),
                "elapsed_s": round(time.time() - t0, 1),
            }
            history.append(rec)
            print(f"[step {step:4d}/{args.steps}] {rec}", flush=True)
            if rt_run is not None:
                rt_run.log(step, metrics={k: float(v) for k, v in rec.items() if k != "step"})

    torch.save({"student": student.state_dict(), "args": vars(args)}, out_dir / f"student_seed{args.seed}.pt")

    # --- Full E10a Meanpool Gate ---
    student.eval()
    print("\n=== Running E10a Meanpool Evaluation Gate ===", flush=True)

    @torch.no_grad()
    def encode_paths(paths, apply_occ=False, batch_size=8):
        erng = np.random.default_rng(99)
        vecs = []
        for start in range(0, len(paths), batch_size):
            batch_clips = []
            for vp in paths[start : start + batch_size]:
                fr = decode_clip_frames(vp, num_frames=args.frames)
                if apply_occ:
                    tu, cu = aug_bank[int(erng.integers(0, len(aug_bank)))]
                    fr = apply_blender_occlusion(fr, tu, cu)
                batch_clips.append(np.stack(fr, axis=0))
            xb = prep_batch(batch_clips)
            toks = forward_video_tokens(student, xb)
            vecs.append(toks.float().mean(dim=1).cpu().numpy())
        return np.concatenate(vecs, axis=0)

    X_tr = encode_paths([x[0] for x in dyn["TRAIN"]])
    y_tr = np.array([x[1] for x in dyn["TRAIN"]], dtype=np.float32)
    X_va = encode_paths([x[0] for x in dyn["VAL"]])
    y_va = np.array([x[1] for x in dyn["VAL"]], dtype=np.float32)
    X_te = encode_paths([x[0] for x in dyn["TEST"]])
    y_te = np.array([x[1] for x in dyn["TEST"]], dtype=np.float32)
    X_te_occ = encode_paths([x[0] for x in dyn["TEST"]], apply_occ=True)

    r100 = fit_eval_ridge(X_tr, y_tr, X_va, y_va, X_te, y_te)
    occ_preds = r100["model"].predict(r100["scaler"].transform(X_te_occ))
    occ_mae = float(mean_absolute_error(y_te, occ_preds))
    occ_r2 = float(r2_score(y_te, occ_preds))

    low_label = {}
    for fn_name, frac in (("5pct", 0.05), ("1pct", 0.01)):
        maes = []
        n_sub = max(20, int(round(len(X_tr) * frac)))
        for s in (0, 1, 2):
            idx = np.random.default_rng(s).choice(len(X_tr), size=n_sub, replace=False)
            maes.append(fit_eval_ridge(X_tr[idx], y_tr[idx], X_va, y_va, X_te, y_te)["test_mae"])
        low_label[fn_name] = {"mae_mean": round(float(np.mean(maes)), 4), "mae_sd": round(float(np.std(maes)), 4)}

    ped = load_echonet_pediatric_a4c(Path(args.pediatric_dir))
    r_ped = fit_eval_ridge(
        encode_paths([x[0] for x in ped["TRAIN"]]), np.array([x[1] for x in ped["TRAIN"]], dtype=np.float32),
        encode_paths([x[0] for x in ped["VAL"]]), np.array([x[1] for x in ped["VAL"]], dtype=np.float32),
        encode_paths([x[0] for x in ped["TEST"]]), np.array([x[1] for x in ped["TEST"]], dtype=np.float32),
    )

    tee_paths, tee_y = load_tee_view(Path(args.tee_dir))
    Xt = encode_paths(tee_paths)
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
        "echonet_tee_view_5fold": {
            "balanced_acc_mean": round(float(np.mean(tee_accs)), 4),
            "balanced_acc_sd": round(float(np.std(tee_accs)), 4),
            "n_clips": len(tee_paths),
            "n_classes": len(set(tee_y.tolist())),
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
            },
        )
        rt_run.finish(status="completed", links={"gcs_results": https_uri} if synced else {})
    print(f"[DONE] E10a finished -> {out_dir / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
