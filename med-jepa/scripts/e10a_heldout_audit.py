#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "av>=14.0.0",
#   "einops",
#   "numpy>=2.0.0",
#   "pillow>=11.0.0",
#   "scikit-learn>=1.6.0",
#   "timm",
#   "torch>=2.6.0",
#   "torchvision>=0.21.0",
# ]
# ///
"""E10a Held-Out Shadow + 8-Step Time-Readout Audit on Saved E10a EchoJEPA Checkpoints.

Addresses Sparkie's rigor catch:
  Evaluates frozen EchoJEPA-ViT-L, all 3 seeds of `E10a EchoJEPA + Blender`, and all 3 seeds of
  `E10a EchoJEPA + Cutout` on STRICTLY HELD-OUT Blender test shadows (`seq_0160..0199`) using
  BOTH `meanpool` and 8-step `time_readout`.
"""

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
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


def prep_echo_tensor(clips, device):
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]
    out = []
    for clip in clips:
        v = torch.from_numpy(clip).permute(0, 3, 1, 2).to(device).float() / 255.0
        v = F.interpolate(v, size=(224, 224), mode="bilinear", antialias=True)
        out.append(((v - mean) / std).permute(1, 0, 2, 3))
    return torch.stack(out)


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


def build_echojepa_backbone(work: Path):
    sys.path.append(str(work / "EchoJEPA"))
    from src.models import vision_transformer as vit
    return vit.vit_large(
        img_size=224, num_frames=16, patch_size=16, tubelet_size=2, uniform_power=True, use_rope=True
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dynamic-dir", default="/var/tmp/jepas-assets/stanford-aimi/echonet-dynamic/unpacked/EchoNet-Dynamic")
    p.add_argument("--us-aug-dir", default="/var/tmp/jepas-assets/blender-us-aug/v1")
    p.add_argument("--output-dir", default="/home/f0rodo/training/jepas-med/med-jepa/runs/e10a_heldout_time8_audit")
    p.add_argument("--bucket", default="gavel-mrf-dev-sparkie")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = Path.home() / ".cache" / "echojepa"

    dyn = load_echonet_dynamic(Path(args.dynamic_dir))
    # Strictly held-out test shadows: seq_0160..0199
    seqs = sorted(Path(args.us_aug_dir).glob("seq_*"))[160:]
    test_shadows = [(np.load(s / "transmission.npy"), np.load(s / "clutter.npy")) for s in seqs if (s / "transmission.npy").exists()]
    print(f"[audit] Evaluating on {len(test_shadows)} STRICTLY HELD-OUT test shadows (seq_0160..0199)", flush=True)

    # Discover saved E10a checkpoints across runs/ and sparkie-jobs/
    ckpts = {"frozen_echojepa": None}
    for name in (
        "e10a_echojepa_blender_s0", "e10a_echojepa_blender_s1", "e10a_echojepa_blender_s2",
        "e10a_echojepa_cutout_s0", "e10a_echojepa_cutout_s1", "e10a_echojepa_cutout_s2",
    ):
        cands = (
            glob.glob(f"/home/f0rodo/training/jepas-med/med-jepa/runs/{name}/student_seed*.pt")
            + glob.glob(f"/var/tmp/sparkie-jobs/*/src/cd-jepa/out/{name}/student_seed*.pt")
        )
        if cands:
            ckpts[name] = cands[0]
    print(f"[audit] Found checkpoints: {list(ckpts.keys())}", flush=True)

    y_tr = np.array([x[1] for x in dyn["TRAIN"]], dtype=np.float32)
    y_va = np.array([x[1] for x in dyn["VAL"]], dtype=np.float32)
    y_te = np.array([x[1] for x in dyn["TEST"]], dtype=np.float32)

    rt_run = None
    if runtrack is not None:
        try:
            rt_client = runtrack.Client(os.environ.get("RUNTRACK_URL", "http://127.0.0.1:8765"))
            rt_run = rt_client.start(
                project="med-jepa",
                name="e10a_heldout_time8_audit",
                model="echojepa-vitl-e10a-audit",
                config=vars(args),
                datasets=["aimi-echonet-dynamic", "blender-us-aug-v1"],
            )
        except Exception:
            pass

    results = {}
    for step, (name, ck_path) in enumerate(ckpts.items(), start=1):
        model = build_echojepa_backbone(work)
        if ck_path is None:
            st = torch.load(work / "echojepa-vitl.pt", map_location="cpu", weights_only=True, mmap=True)["target_encoder"]
            st = {k.replace("module.", "").replace("backbone.", ""): v for k, v in st.items()}
            model.load_state_dict(st, strict=True)
        else:
            st = torch.load(ck_path, map_location="cpu", weights_only=False)["student"]
            model.load_state_dict(st, strict=True)
        model = model.to(device).eval()

        @torch.no_grad()
        def enc(paths, occ=False, bs=12):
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
                    toks = model(x).float()
                ms.append(toks.mean(dim=1).cpu().numpy())
                ts.append(toks.reshape(toks.shape[0], 8, 196, -1).mean(dim=2).reshape(toks.shape[0], -1).cpu().numpy())
            return np.concatenate(ms), np.concatenate(ts)

        Xm_tr, Xt_tr = enc([x[0] for x in dyn["TRAIN"]])
        Xm_va, Xt_va = enc([x[0] for x in dyn["VAL"]])
        Xm_te, Xt_te = enc([x[0] for x in dyn["TEST"]])
        Xm_occ, Xt_occ = enc([x[0] for x in dyn["TEST"]], occ=True)

        m_cln, m_cln_r2, m_mod, m_sc = fit_eval_ridge(Xm_tr, y_tr, Xm_va, y_va, Xm_te, y_te)
        t_cln, t_cln_r2, t_mod, t_sc = fit_eval_ridge(Xt_tr, y_tr, Xt_va, y_va, Xt_te, y_te)
        pm_occ = m_mod.predict(m_sc.transform(Xm_occ))
        pt_occ = t_mod.predict(t_sc.transform(Xt_occ))

        entry = {
            "meanpool_clean_mae": m_cln,
            "meanpool_heldout_occ_mae": round(float(mean_absolute_error(y_te, pm_occ)), 4),
            "meanpool_heldout_occ_r2": round(float(r2_score(y_te, pm_occ)), 4),
            "time8_clean_mae": t_cln,
            "time8_heldout_occ_mae": round(float(mean_absolute_error(y_te, pt_occ)), 4),
            "time8_heldout_occ_r2": round(float(r2_score(y_te, pt_occ)), 4),
        }
        results[name] = entry
        print(f"[audit] {name:26s} | {entry}", flush=True)
        (out_dir / "results.json").write_text(json.dumps(results, indent=2))
        if rt_run is not None:
            rt_run.log(step, metrics={f"{name}_{k}": float(v) for k, v in entry.items()})
        del model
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
    print(f"[DONE] E10a held-out shadow + time8 audit saved to {out_dir / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
