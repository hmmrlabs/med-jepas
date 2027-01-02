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
"""E16c: Zero-Shot RelAttn Stacked on Frozen EchoJEPA & 3-Seed E10a Checkpoints (Zero Retraining).

Reuses the already-trained Layer-0 `RelNet` (`runs/e16_relattn_jepa_s0/relnet.pt`, trained
strictly on `seq_0000..0159`) and evaluates Zero-Shot RelAttn across:
  - Gamma schedules:
      * `gamma_0.0`       : No RelAttn (baseline control)
      * `gamma_0.5`       : Uniform 0.5 across all 24 layers
      * `gamma_1.0`       : Uniform 1.0 across all 24 layers (E16a winning setting)
      * `gamma_early1.0`  : 1.0 on early layers 1-8 ONLY, 0.0 on layers 9-24 (tests early-layer hypothesis!)
  - Backends:
      * `frozen_echojepa` (target_encoder)
      * `e10a_echojepa_blender_s0`, `s1`, `s2` (our 3-seed E10a winners!)

Strictly evaluated on HELD-OUT test shadows (`seq_0160..0199`) with both `meanpool` and `time8`,
plus held-out `EchoNet-Pediatric` A4C and 8-class `EchoNet-TEE-View`.
"""

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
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


def apply_blender_occlusion(frames, trans_u8, clutter_u8):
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
        out.append((np.clip(f * trans + clut, 0.0, 1.0) * 255.0).astype(np.uint8))
    return out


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


def tokens_to_mean_and_time8(toks_1d: torch.Tensor):
    B, N, D = toks_1d.shape
    return toks_1d.mean(dim=1).cpu().numpy(), toks_1d.reshape(B, 8, 196, D).mean(dim=2).reshape(B, 8 * D).cpu().numpy()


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
    return round(float(mean_absolute_error(y_te, preds)), 4), round(float(r2_score(y_te, preds)), 4), best_m, scaler


class Layer0ReliabilityNet(nn.Module):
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
        return torch.sigmoid(self.net(x_bcthw).flatten(1))


@torch.no_grad()
def forward_relattn(backbone, x: torch.Tensor, reliability: torch.Tensor | None, gammas: list[float]) -> torch.Tensor:
    B, C, T_in, H, W = x.shape
    T = T_in // backbone.tubelet_size
    H_p = H // backbone.patch_size
    W_p = W // backbone.patch_size
    if not backbone.handle_nonsquare_inputs:
        T = H_p = W_p = None
    toks = backbone.patch_embed(x)
    log_r = torch.log(reliability.clamp(min=0.02, max=1.0))[:, None, None, :] if reliability is not None else None
    for l, blk in enumerate(backbone.blocks):
        g = gammas[l]
        attn_mask = (g * log_r).to(toks.dtype) if (log_r is not None and g > 0.0) else None
        toks = blk(toks, mask=None, attn_mask=attn_mask, T=T, H_patches=H_p, W_patches=W_p)
    if backbone.norm is not None:
        toks = backbone.norm(toks)
    return toks


def build_echojepa(work: Path, ckpt_path: str | None, device: str):
    sys.path.append(str(work / "EchoJEPA"))
    from src.models import vision_transformer as vit

    model = vit.vit_large(img_size=224, num_frames=16, patch_size=16, tubelet_size=2, uniform_power=True, use_rope=True)
    if ckpt_path is None:
        st = torch.load(work / "echojepa-vitl.pt", map_location="cpu", weights_only=True, mmap=True)["target_encoder"]
        st = {k.replace("module.", "").replace("backbone.", ""): v for k, v in st.items()}
    else:
        st = torch.load(ckpt_path, map_location="cpu", weights_only=False)["student"]
    model.load_state_dict(st, strict=True)
    return model.to(device).eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--relnet-ckpt", default="/home/f0rodo/training/jepas-med/med-jepa/runs/e16_relattn_jepa_s0/relnet.pt")
    p.add_argument("--dynamic-dir", default="/var/tmp/jepas-assets/stanford-aimi/echonet-dynamic/unpacked/EchoNet-Dynamic")
    p.add_argument("--pediatric-dir", default="/var/tmp/jepas-assets/stanford-aimi/echonet-pediatric/raw/pediatric_echo_avi/A4C")
    p.add_argument("--tee-dir", default="/var/tmp/jepas-assets/stanford-aimi/echonet-tee-view/raw")
    p.add_argument("--us-aug-dir", default="/var/tmp/jepas-assets/blender-us-aug/v1")
    p.add_argument("--output-dir", default="/home/f0rodo/training/jepas-med/med-jepa/runs/e16c_relattn_stack_e10a")
    p.add_argument("--bucket", default="gavel-mrf-dev-sparkie")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = Path.home() / ".cache" / "echojepa"

    rel_net = Layer0ReliabilityNet().to(device)
    rel_net.load_state_dict(torch.load(args.relnet_ckpt, map_location=device, weights_only=True))
    rel_net.eval()

    dyn = load_echonet_dynamic(Path(args.dynamic_dir))
    ped = load_echonet_pediatric_a4c(Path(args.pediatric_dir))
    tee_paths, tee_y = load_tee_view(Path(args.tee_dir))
    seqs = sorted(Path(args.us_aug_dir).glob("seq_*"))[160:]
    test_shadows = [(np.load(s / "transmission.npy"), np.load(s / "clutter.npy")) for s in seqs if (s / "transmission.npy").exists()]

    ckpts = {"frozen_echojepa": None}
    for name in ("e10a_echojepa_blender_s0", "e10a_echojepa_blender_s1", "e10a_echojepa_blender_s2"):
        cands = (
            glob.glob(f"/home/f0rodo/training/jepas-med/med-jepa/runs/{name}/student_seed*.pt")
            + glob.glob(f"/var/tmp/sparkie-jobs/*/src/cd-jepa/out/{name}/student_seed*.pt")
        )
        if cands:
            ckpts[name] = cands[0]
    print(f"[e16c] Evaluating Zero-Shot RelAttn on: {list(ckpts.keys())}", flush=True)

    # Gamma schedules (24 layers)
    schedules = {
        "gamma_0.0": [0.0] * 24,
        "gamma_0.5": [0.5] * 24,
        "gamma_1.0": [1.0] * 24,
        "gamma_early1.0": [1.0] * 8 + [0.0] * 16,
    }

    y_tr = np.array([x[1] for x in dyn["TRAIN"]], dtype=np.float32)
    y_va = np.array([x[1] for x in dyn["VAL"]], dtype=np.float32)
    y_te = np.array([x[1] for x in dyn["TEST"]], dtype=np.float32)

    rt_run = None
    if runtrack is not None:
        try:
            rt_client = runtrack.Client(os.environ.get("RUNTRACK_URL", "http://127.0.0.1:8765"))
            rt_run = rt_client.start(
                project="med-jepa",
                name="e16c_relattn_stack_e10a",
                model="zeroshot-relattn+e10a-echojepa-3seed",
                config=vars(args),
                datasets=["aimi-echonet-dynamic", "aimi-echonet-pediatric", "aimi-echonet-tee-view", "blender-us-aug-v1"],
            )
        except Exception:
            pass

    all_res = {}
    step = 0
    for bname, ck_path in ckpts.items():
        backbone = build_echojepa(work, ck_path, device)
        all_res[bname] = {}

        # Fit clean probes with gamma=0 (standard clean identity — NO clean degradation!)
        @torch.no_grad()
        def enc_batch(paths, gammas, occ=False, use_rel=True, bs=12):
            erng = np.random.default_rng(123)
            ms, ts = [], []
            for i in range(0, len(paths), bs):
                clips = []
                for vp in paths[i : i + bs]:
                    fr = decode_clip_frames(vp, 16)
                    if occ:
                        tu, cu = test_shadows[int(erng.integers(0, len(test_shadows)))]
                        fr = apply_blender_occlusion(fr, tu, cu)
                    clips.append(np.stack(fr, axis=0))
                x = prep_echo_tensor(clips, device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    r_est = rel_net(x) if use_rel else None
                    toks = forward_relattn(backbone, x, r_est, gammas).float()
                mv, tv = tokens_to_mean_and_time8(toks)
                ms.append(mv)
                ts.append(tv)
            return np.concatenate(ms), np.concatenate(ts)

        Xm_tr, Xt_tr = enc_batch([x[0] for x in dyn["TRAIN"]], schedules["gamma_0.0"], use_rel=False)
        Xm_va, Xt_va = enc_batch([x[0] for x in dyn["VAL"]], schedules["gamma_0.0"], use_rel=False)
        Xm_te, Xt_te = enc_batch([x[0] for x in dyn["TEST"]], schedules["gamma_0.0"], use_rel=False)
        m_cln, m_cln_r2, m_mod, m_sc = fit_eval_ridge(Xm_tr, y_tr, Xm_va, y_va, Xm_te, y_te)
        t_cln, t_cln_r2, t_mod, t_sc = fit_eval_ridge(Xt_tr, y_tr, Xt_va, y_va, Xt_te, y_te)

        # Evaluate each gamma schedule on strictly held-out test shadows (seq_0160..0199)
        sched_res = {}
        for sname, gammas in schedules.items():
            Xm_occ, Xt_occ = enc_batch([x[0] for x in dyn["TEST"]], gammas, occ=True, use_rel=(sname != "gamma_0.0"))
            pm = m_mod.predict(m_sc.transform(Xm_occ))
            pt = t_mod.predict(t_sc.transform(Xt_occ))
            sched_res[sname] = {
                "meanpool_occ_mae": round(float(mean_absolute_error(y_te, pm)), 4),
                "meanpool_occ_r2": round(float(r2_score(y_te, pm)), 4),
                "time8_occ_mae": round(float(mean_absolute_error(y_te, pt)), 4),
                "time8_occ_r2": round(float(r2_score(y_te, pt)), 4),
            }
            print(f"[e16c] {bname:25s} | {sname:15s} | clean_t8={t_cln} | occ_t8={sched_res[sname]['time8_occ_mae']} (R2={sched_res[sname]['time8_occ_r2']}) | occ_m={sched_res[sname]['meanpool_occ_mae']}", flush=True)

        # Pediatric & TEE for frozen_echojepa with gamma_1.0 (completing the missing E16a transfer eval!)
        extra = {}
        if bname == "frozen_echojepa":
            yp_tr = np.array([x[1] for x in ped["TRAIN"]], dtype=np.float32)
            yp_va = np.array([x[1] for x in ped["VAL"]], dtype=np.float32)
            yp_te = np.array([x[1] for x in ped["TEST"]], dtype=np.float32)
            ped_mae, ped_r2, _, _ = fit_eval_ridge(
                enc_batch([x[0] for x in ped["TRAIN"]], schedules["gamma_1.0"], use_rel=True)[0], yp_tr,
                enc_batch([x[0] for x in ped["VAL"]], schedules["gamma_1.0"], use_rel=True)[0], yp_va,
                enc_batch([x[0] for x in ped["TEST"]], schedules["gamma_1.0"], use_rel=True)[0], yp_te,
            )
            Xtee, _ = enc_batch(tee_paths, schedules["gamma_1.0"], use_rel=True)
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            accs = []
            for tr_i, te_i in skf.split(Xtee, tee_y):
                sc = StandardScaler()
                clf = LogisticRegression(max_iter=1000, C=1.0).fit(sc.fit_transform(Xtee[tr_i]), tee_y[tr_i])
                accs.append(float(balanced_accuracy_score(tee_y[te_i], clf.predict(sc.transform(Xtee[te_i])))))
            extra = {
                "gamma_1.0_pediatric_mae": ped_mae,
                "gamma_1.0_pediatric_r2": ped_r2,
                "gamma_1.0_tee_bacc": round(float(np.mean(accs)), 4),
            }

        all_res[bname] = {"clean_mean_mae": m_cln, "clean_time8_mae": t_cln, "schedules": sched_res, **extra}
        (out_dir / "results.json").write_text(json.dumps(all_res, indent=2))
        step += 1
        if rt_run is not None:
            rt_run.log(step, metrics={
                f"{bname}_g0_t8": sched_res["gamma_0.0"]["time8_occ_mae"],
                f"{bname}_g05_t8": sched_res["gamma_0.5"]["time8_occ_mae"],
                f"{bname}_g1_t8": sched_res["gamma_1.0"]["time8_occ_mae"],
                f"{bname}_ge1_t8": sched_res["gamma_early1.0"]["time8_occ_mae"],
            })
        del backbone
        torch.cuda.empty_cache()

    gcs_uri = f"gs://{args.bucket}/med-jepa/runs/{out_dir.name}"
    https_uri = f"https://storage.googleapis.com/{args.bucket}/med-jepa/runs/{out_dir.name}"
    gcloud = os.environ.get("GCLOUD") or str(Path.home() / ".local" / "bin" / "gcloud")
    env = os.environ.copy()
    env["CLOUDSDK_AUTH_ACCESS_TOKEN_FILE"] = str(Path.home() / ".local" / "state" / "sparkie-bot" / "gcp" / "token")
    env["CLOUDSDK_CORE_DISABLE_PROMPTS"] = "1"
    ok = subprocess.run([gcloud, "storage", "rsync", "-r", str(out_dir), gcs_uri], env=env, capture_output=True).returncode == 0
    if rt_run is not None:
        rt_run.finish(status="completed", links={"gcs_results": https_uri} if ok else {})
    print(f"[DONE] E16c finished -> {out_dir / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
