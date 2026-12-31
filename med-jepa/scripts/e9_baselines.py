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
"""E9 frozen-encoder baselines on Stanford AIMI EchoNet-Dynamic, Pediatric, and TEE-View.

Follows the E6-E8 permanent guardrails:
  - Strictly plain `meanpool` over spatial & temporal patch tokens (NO untouched pooling head).
  - Evaluates 1%, 5% (3 random subsampling seeds), and 100% labelled EchoNet-Dynamic LVEF
    (MAE in percentage points, R^2), plus held-out EchoNet-Pediatric A4C LVEF and
    EchoNet-TEE-View balanced accuracy.
  - Optionally evaluates occluded EchoNet-Dynamic TEST clips using the Blender ultrasound
    shadow overlay bank (`blender-us-aug`) to establish the E10a occlusion degradation floor.
  - Logs live metrics to Runtrack and syncs results/logs to GCS.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import av
import numpy as np
import torch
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


def decode_clip_frames(video_path: Path, num_frames: int = 16) -> list[np.ndarray]:
    """Decode `num_frames` evenly spaced RGB frames from an .avi clip via PyAV."""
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
    """Composite a (T, H, W) Blender acoustic shadow + clutter sequence onto RGB frames."""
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


class MeanpoolVisionEncoder:
    """Extracts spatial-patch meanpool (NO untouched pooling head) for SigLIP or DINOv2."""

    def __init__(self, model_id: str, device: str):
        self.model_id = model_id
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(device)
        self.model.eval()
        self.is_siglip = hasattr(self.model, "vision_model")

    @torch.no_grad()
    def encode_clip(self, frames: list[np.ndarray]) -> np.ndarray:
        imgs = [Image.fromarray(x).convert("RGB") for x in frames]
        px = self.processor(images=imgs, return_tensors="pt")["pixel_values"].to(
            self.device, dtype=torch.bfloat16
        )
        if self.is_siglip:
            out = self.model.vision_model(pixel_values=px).last_hidden_state
            # Plain spatial meanpool over all patch tokens, then temporal meanpool across frames
            clip_vec = out.float().mean(dim=1).mean(dim=0)
        else:
            out = self.model(pixel_values=px).last_hidden_state
            # Drop CLS token (index 0) and meanpool spatial patches + frames
            clip_vec = out[:, 1:, :].float().mean(dim=1).mean(dim=0)
        return clip_vec.cpu().numpy().astype(np.float32)


def extract_or_load_features(
    encoder: MeanpoolVisionEncoder,
    video_paths: list[Path],
    cache_path: Path,
    num_frames: int,
    aug_bank: list[tuple[np.ndarray, np.ndarray]] | None = None,
    seed: int = 42,
) -> np.ndarray:
    if cache_path.exists():
        arr = np.load(cache_path)
        if arr.shape[0] == len(video_paths):
            print(f"[cache] Loaded {cache_path.name} shape={arr.shape}", flush=True)
            return arr
    rng = np.random.default_rng(seed)
    feats = []
    t0 = time.time()
    for i, vp in enumerate(video_paths):
        frames = decode_clip_frames(vp, num_frames=num_frames)
        if aug_bank:
            t_u8, c_u8 = aug_bank[int(rng.integers(0, len(aug_bank)))]
            frames = apply_blender_occlusion(frames, t_u8, c_u8)
        feats.append(encoder.encode_clip(frames))
        if (i + 1) % 500 == 0 or (i + 1) == len(video_paths):
            print(
                f"  [{cache_path.stem}] {i+1}/{len(video_paths)} ({time.time()-t0:.1f}s)",
                flush=True,
            )
    arr = np.stack(feats, axis=0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, arr)
    return arr


def fit_eval_ridge(
    X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, X_te: np.ndarray, y_te: np.ndarray
) -> dict:
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)
    X_te_s = scaler.transform(X_te)
    best_alpha, best_val_mae, best_model = None, 1e9, None
    for alpha in (1.0, 10.0, 100.0, 1000.0, 10000.0):
        m = Ridge(alpha=alpha)
        m.fit(X_tr_s, y_tr)
        val_mae = float(mean_absolute_error(y_va, m.predict(X_va_s)))
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_alpha = alpha
            best_model = m
    preds = best_model.predict(X_te_s)
    return {
        "alpha": best_alpha,
        "val_mae": round(best_val_mae, 4),
        "test_mae": round(float(mean_absolute_error(y_te, preds)), 4),
        "test_r2": round(float(r2_score(y_te, preds)), 4),
        "model": best_model,
        "scaler": scaler,
    }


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


def load_us_aug_bank(aug_dir: Path | None) -> list[tuple[np.ndarray, np.ndarray]]:
    if aug_dir is None or not aug_dir.exists():
        return []
    bank = []
    for seq in sorted(aug_dir.glob("seq_*")):
        tp, cp = seq / "transmission.npy", seq / "clutter.npy"
        if tp.exists() and cp.exists():
            bank.append((np.load(tp), np.load(cp)))
    print(f"[blender-us-aug] Loaded {len(bank)} occlusion sequences from {aug_dir}", flush=True)
    return bank


def gcs_sync(local_dir: Path, gcs_uri: str):
    gcloud = os.environ.get("GCLOUD") or str(Path.home() / ".local" / "bin" / "gcloud")
    token_file = os.environ.get(
        "CLOUDSDK_AUTH_ACCESS_TOKEN_FILE",
        str(Path.home() / ".local" / "state" / "sparkie-bot" / "gcp" / "token"),
    )
    env = os.environ.copy()
    env["CLOUDSDK_AUTH_ACCESS_TOKEN_FILE"] = token_file
    env["CLOUDSDK_CORE_DISABLE_PROMPTS"] = "1"
    cmd = [gcloud, "storage", "rsync", "-r", "--exclude", "(.*/)?cache/", str(local_dir), gcs_uri]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"[gcs] WARNING rsync failed: {res.stderr.strip()}", flush=True)
    else:
        print(f"[gcs] Synced {local_dir} -> {gcs_uri}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["google/medsiglip-448", "facebook/dinov2-base"])
    p.add_argument("--dynamic-dir", default="/var/tmp/jepas-assets/stanford-aimi/echonet-dynamic/unpacked/EchoNet-Dynamic")
    p.add_argument("--pediatric-dir", default="/var/tmp/jepas-assets/stanford-aimi/echonet-pediatric/raw/pediatric_echo_avi/A4C")
    p.add_argument("--tee-dir", default="/var/tmp/jepas-assets/stanford-aimi/echonet-tee-view/raw")
    p.add_argument("--us-aug-dir", default="/var/tmp/jepas-assets/blender-us-aug/v1")
    p.add_argument("--output-dir", default="/home/f0rodo/training/jepas-med/med-jepa/runs/e9_frozen_baselines")
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--bucket", default="gavel-mrf-dev-sparkie")
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "cache"
    gcs_uri = f"gs://{args.bucket}/med-jepa/runs/{out_dir.name}"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[e9] Device={device}, models={args.models}", flush=True)

    dyn = load_echonet_dynamic(Path(args.dynamic_dir))
    ped = load_echonet_pediatric_a4c(Path(args.pediatric_dir))
    tee_paths, tee_y = load_tee_view(Path(args.tee_dir))
    aug_bank = load_us_aug_bank(Path(args.us_aug_dir))
    print(
        f"[e9] Loaded Dynamic ({len(dyn['TRAIN'])}/{len(dyn['VAL'])}/{len(dyn['TEST'])}), "
        f"Pediatric A4C ({len(ped['TRAIN'])}/{len(ped['VAL'])}/{len(ped['TEST'])}), "
        f"TEE-View ({len(tee_paths)} clips, {len(set(tee_y.tolist()))} classes)",
        flush=True,
    )

    rt_run = None
    if runtrack is not None:
        try:
            rt_client = runtrack.Client("http://127.0.0.1:8765")
            rt_run = rt_client.start(
                project="med-jepa",
                name="e9_frozen_baselines",
                model=",".join(m.split("/")[-1] for m in args.models),
                config=vars(args),
                datasets=["aimi-echonet-dynamic", "aimi-echonet-pediatric", "aimi-echonet-tee-view"],
            )
            print(f"[runtrack] Started run id={rt_run.id}", flush=True)
        except Exception as e:
            print(f"[runtrack] Warning: {e}", flush=True)

    all_results = {}
    for step, model_id in enumerate(args.models, start=1):
        mkey = model_id.split("/")[-1]
        print(f"\n=== E9 Frozen Baseline (meanpool): {model_id} ===", flush=True)
        enc = MeanpoolVisionEncoder(model_id, device=device)

        X_tr = extract_or_load_features(enc, [x[0] for x in dyn["TRAIN"]], cache_dir / f"{mkey}_dyn_train.npy", args.frames)
        y_tr = np.array([x[1] for x in dyn["TRAIN"]], dtype=np.float32)
        X_va = extract_or_load_features(enc, [x[0] for x in dyn["VAL"]], cache_dir / f"{mkey}_dyn_val.npy", args.frames)
        y_va = np.array([x[1] for x in dyn["VAL"]], dtype=np.float32)
        X_te = extract_or_load_features(enc, [x[0] for x in dyn["TEST"]], cache_dir / f"{mkey}_dyn_test.npy", args.frames)
        y_te = np.array([x[1] for x in dyn["TEST"]], dtype=np.float32)

        # 100%, 5% (3 seeds), 1% (3 seeds) EchoNet-Dynamic LVEF
        r100 = fit_eval_ridge(X_tr, y_tr, X_va, y_va, X_te, y_te)
        low_label = {}
        for frac_name, frac in (("5pct", 0.05), ("1pct", 0.01)):
            maes, r2s = [], []
            n_sub = max(20, int(round(len(X_tr) * frac)))
            for seed in (0, 1, 2):
                rng = np.random.default_rng(seed)
                idx = rng.choice(len(X_tr), size=n_sub, replace=False)
                res = fit_eval_ridge(X_tr[idx], y_tr[idx], X_va, y_va, X_te, y_te)
                maes.append(res["test_mae"])
                r2s.append(res["test_r2"])
            low_label[frac_name] = {
                "mae_mean": round(float(np.mean(maes)), 4),
                "mae_sd": round(float(np.std(maes)), 4),
                "r2_mean": round(float(np.mean(r2s)), 4),
                "per_seed_mae": maes,
            }

        # Occluded EchoNet-Dynamic TEST (E10a floor, if blender-us-aug bank exists)
        occ_res = None
        if aug_bank:
            X_te_occ = extract_or_load_features(
                enc, [x[0] for x in dyn["TEST"]], cache_dir / f"{mkey}_dyn_test_us_occ.npy",
                args.frames, aug_bank=aug_bank, seed=99
            )
            preds_occ = r100["model"].predict(r100["scaler"].transform(X_te_occ))
            occ_mae = float(mean_absolute_error(y_te, preds_occ))
            occ_r2 = float(r2_score(y_te, preds_occ))
            occ_res = {
                "test_mae": round(occ_mae, 4),
                "test_r2": round(occ_r2, 4),
                "mae_degradation": round(occ_mae - r100["test_mae"], 4),
            }

        # Held-out Pediatric A4C LVEF
        Xp_tr = extract_or_load_features(enc, [x[0] for x in ped["TRAIN"]], cache_dir / f"{mkey}_ped_train.npy", args.frames)
        yp_tr = np.array([x[1] for x in ped["TRAIN"]], dtype=np.float32)
        Xp_va = extract_or_load_features(enc, [x[0] for x in ped["VAL"]], cache_dir / f"{mkey}_ped_val.npy", args.frames)
        yp_va = np.array([x[1] for x in ped["VAL"]], dtype=np.float32)
        Xp_te = extract_or_load_features(enc, [x[0] for x in ped["TEST"]], cache_dir / f"{mkey}_ped_test.npy", args.frames)
        yp_te = np.array([x[1] for x in ped["TEST"]], dtype=np.float32)
        r_ped = fit_eval_ridge(Xp_tr, yp_tr, Xp_va, yp_va, Xp_te, yp_te)

        # Held-out TEE-View balanced accuracy (5-fold stratified CV)
        Xt = extract_or_load_features(enc, tee_paths, cache_dir / f"{mkey}_tee.npy", args.frames)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        tee_accs = []
        for tr_i, te_i in skf.split(Xt, tee_y):
            sc = StandardScaler()
            clf = LogisticRegression(max_iter=1000, C=1.0)
            clf.fit(sc.fit_transform(Xt[tr_i]), tee_y[tr_i])
            tee_accs.append(float(balanced_accuracy_score(tee_y[te_i], clf.predict(sc.transform(Xt[te_i])))))

        res_entry = {
            "model_id": model_id,
            "echonet_dynamic_100pct": {"test_mae": r100["test_mae"], "test_r2": r100["test_r2"], "alpha": r100["alpha"]},
            "echonet_dynamic_low_label": low_label,
            "echonet_dynamic_blender_occluded": occ_res,
            "echonet_pediatric_a4c": {"test_mae": r_ped["test_mae"], "test_r2": r_ped["test_r2"]},
            "echonet_tee_view_5fold": {
                "balanced_acc_mean": round(float(np.mean(tee_accs)), 4),
                "balanced_acc_sd": round(float(np.std(tee_accs)), 4),
            },
        }
        all_results[mkey] = res_entry
        print(json.dumps({mkey: res_entry}, indent=2), flush=True)
        (out_dir / "summary.json").write_text(json.dumps(all_results, indent=2))

        if rt_run is not None:
            m_log = {
                f"{mkey}_dyn_100_mae": r100["test_mae"],
                f"{mkey}_dyn_5pct_mae": low_label["5pct"]["mae_mean"],
                f"{mkey}_dyn_1pct_mae": low_label["1pct"]["mae_mean"],
                f"{mkey}_ped_mae": r_ped["test_mae"],
                f"{mkey}_tee_bacc": res_entry["echonet_tee_view_5fold"]["balanced_acc_mean"],
            }
            if occ_res:
                m_log[f"{mkey}_dyn_occ_mae"] = occ_res["test_mae"]
            rt_run.log(step, metrics=m_log)

        del enc
        torch.cuda.empty_cache()

    gcs_sync(out_dir, gcs_uri)
    https_uri = f"https://storage.googleapis.com/{args.bucket}/med-jepa/runs/{out_dir.name}"
    if rt_run is not None:
        rt_run.finish(status="completed", links={"gcs_results": https_uri})
    print(f"\n[DONE] E9 frozen baselines saved to {out_dir / 'summary.json'} and synced to {gcs_uri}", flush=True)


if __name__ == "__main__":
    main()
