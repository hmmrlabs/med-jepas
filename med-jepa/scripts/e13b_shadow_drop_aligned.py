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
"""E13b: LayerNorm-Aligned Layer-0 Shadow-Drop + Native Predictor Inpainting, Standalone & Stacked with E10a.

Fixes the two exact diagnostic issues found in E13:
  1. Aligns `ctx_enc` tokens, `predictor` outputs, and clean `tgt_enc` tokens via per-token
     `F.layer_norm(..., (1024,))` so `time8` readout has zero scale/offset mismatch.
  2. Tightens `ShadowNet` threshold (0.55) with balanced clean/occluded training so clean false
     positives stay near 0% while accurately flagging held-out shadows (`seq_0160..0199`).
  3. Tests stacking Layer-0 Shadow-Drop + Native Predictor Inpainting on BOTH:
     - Frozen `EchoJEPA-ViT-L`
     - Our winning `E10a EchoJEPA + Blender` (`s1` checkpoint, `6.351` time8 baseline)
"""

import argparse
import csv
import glob
import hashlib
import json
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
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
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


def load_echojepa_parts(work: Path, device: str, e10a_ckpt: str | None = None):
    repo, ck = work / "EchoJEPA", work / "echojepa-vitl.pt"
    sys.path.append(str(repo))
    from src.models import predictor as pred_mod
    from src.models import vision_transformer as vit

    state_all = torch.load(ck, map_location="cpu", weights_only=True, mmap=True)
    clean_sd = lambda d: {k.replace("module.", "").replace("backbone.", ""): v for k, v in d.items()}

    enc = vit.vit_large(img_size=224, num_frames=16, patch_size=16, tubelet_size=2, uniform_power=True, use_rope=True)
    if e10a_ckpt:
        st = torch.load(e10a_ckpt, map_location="cpu", weights_only=False)["student"]
        enc.load_state_dict(st, strict=True)
    else:
        enc.load_state_dict(clean_sd(state_all["target_encoder"]), strict=True)
    enc = enc.to(device).eval()

    prd_sd = clean_sd(state_all["predictor"])
    n_mask_toks = sum(1 for k in prd_sd if k.startswith("mask_tokens."))
    predictor = pred_mod.vit_predictor(
        img_size=(224, 224), patch_size=16, num_frames=16, tubelet_size=2,
        embed_dim=1024, predictor_embed_dim=384, depth=12, num_heads=12,
        uniform_power=True, use_mask_tokens=True, num_mask_tokens=n_mask_toks, use_rope=True,
    )
    predictor.load_state_dict(prd_sd, strict=True)
    predictor = predictor.to(device).eval()
    return enc, predictor


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shadow-steps", type=int, default=500)
    p.add_argument("--shadow-thresh", type=float, default=0.55)
    p.add_argument("--max-drop-frac", type=float, default=0.45)
    p.add_argument("--dynamic-dir", default="/var/tmp/jepas-assets/stanford-aimi/echonet-dynamic/unpacked/EchoNet-Dynamic")
    p.add_argument("--us-aug-dir", default="/var/tmp/jepas-assets/blender-us-aug/v1")
    p.add_argument("--output-dir", default="/home/f0rodo/training/jepas-med/med-jepa/runs/e13b_shadow_drop_aligned")
    p.add_argument("--bucket", default="gavel-mrf-dev-sparkie")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = Path.home() / ".cache" / "echojepa"

    dyn = load_echonet_dynamic(Path(args.dynamic_dir))
    train_shadows, test_shadows = load_us_aug_split(Path(args.us_aug_dir), n_train=160)

    # Locate our winning E10a EchoJEPA + Blender s1 checkpoint
    e10a_cands = (
        glob.glob("/home/f0rodo/training/jepas-med/med-jepa/runs/e10a_echojepa_blender_s1/student_seed*.pt")
        + glob.glob("/var/tmp/sparkie-jobs/*/src/cd-jepa/out/e10a_echojepa_blender_s1/student_seed*.pt")
    )
    e10a_ckpt = e10a_cands[0] if e10a_cands else None
    print(f"[e13b] E10a checkpoint: {e10a_ckpt}", flush=True)

    rt_run = None
    if runtrack is not None:
        try:
            rt_client = runtrack.Client(os.environ.get("RUNTRACK_URL", "http://127.0.0.1:8765"))
            rt_run = rt_client.start(
                project="med-jepa",
                name="e13b_shadow_drop_aligned",
                model="echojepa+e10a+aligned-shadow-drop-predictor",
                config=vars(args),
                datasets=["aimi-echonet-dynamic", "blender-us-aug-v1"],
            )
            print(f"[runtrack] Started run id={rt_run.id}", flush=True)
        except Exception:
            pass

    # --- Stage 1: Train tighter Layer-0 ShadowNet (50/50 clean/occluded for low clean FP!) ---
    rng = np.random.default_rng(42)
    shadow_net = Layer0ShadowNet().to(device)
    opt = torch.optim.AdamW(shadow_net.parameters(), lr=2e-3, weight_decay=1e-4)
    train_paths = [x[0] for x in dyn["TRAIN"]]
    t0 = time.time()
    shadow_net.train()
    for step in range(1, args.shadow_steps + 1):
        idxs = rng.integers(0, len(train_paths), size=6)
        clips, gt_maps = [], []
        for k, idx in enumerate(idxs):
            fr = decode_clip_frames(train_paths[int(idx)], 16)
            if k < 3:
                tu, cu = train_shadows[int(rng.integers(0, len(train_shadows)))]
                occ_fr, hm = apply_blender_occlusion_spatial(fr, tu, cu)
                clips.append(np.stack(occ_fr, axis=0))
                gt_maps.append(hm)
            else:
                clips.append(np.stack(fr, axis=0))
                gt_maps.append(np.zeros((16, 224, 224), dtype=np.float32))
        x = prep_echo_tensor(clips, device)
        gt_bin = (pool_shadow_gt(torch.from_numpy(np.stack(gt_maps, axis=0)).to(device)) > 0.35).float()
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(shadow_net(x), gt_bin)
        loss.backward()
        opt.step()
        if step % 100 == 0:
            print(f"[ShadowNet {step}/{args.shadow_steps}] bce={loss.item():.4f} ({time.time()-t0:.1f}s)", flush=True)
    shadow_net.eval()

    y_tr = np.array([x[1] for x in dyn["TRAIN"]], dtype=np.float32)
    y_va = np.array([x[1] for x in dyn["VAL"]], dtype=np.float32)
    y_te = np.array([x[1] for x in dyn["TEST"]], dtype=np.float32)

    all_results = {}
    backends = [("frozen_echojepa", None)]
    if e10a_ckpt:
        backends.append(("e10a_blender_s1", e10a_ckpt))

    for step_idx, (bname, ckpt_path) in enumerate(backends, start=1):
        print(f"\n=== Evaluating Backend: {bname} ===", flush=True)
        enc, predictor = load_echojepa_parts(work, device, e10a_ckpt=ckpt_path)

        # IMPORTANT FIX: Always apply per-token LayerNorm(..., (1024,)) so clean, ctx, and predictor tokens share exact scale!
        @torch.no_grad()
        def enc_clean_ln(paths, bs=12):
            ms, ts = [], []
            for i in range(0, len(paths), bs):
                clips = [np.stack(decode_clip_frames(vp, 16), axis=0) for vp in paths[i : i + bs]]
                x = prep_echo_tensor(clips, device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    toks = F.layer_norm(enc(x).float(), (1024,))
                mv, tv = tokens_to_mean_and_time8(toks)
                ms.append(mv)
                ts.append(tv)
            return np.concatenate(ms), np.concatenate(ts)

        Xm_tr, Xt_tr = enc_clean_ln([x[0] for x in dyn["TRAIN"]])
        Xm_va, Xt_va = enc_clean_ln([x[0] for x in dyn["VAL"]])
        Xm_te, Xt_te = enc_clean_ln([x[0] for x in dyn["TEST"]])
        probe_m = fit_eval_ridge(Xm_tr, y_tr, Xm_va, y_va, Xm_te, y_te)
        probe_t = fit_eval_ridge(Xt_tr, y_tr, Xt_va, y_va, Xt_te, y_te)

        erng = np.random.default_rng(123)
        arms = ["baseline_occ", "shadownet_drop_pred", "oracle_drop_pred"]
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
                gt_bin = (gt_tok > 0.35).cpu().numpy()
                if 10 < gt_bin.sum() < 1558:
                    sn_aucs.append(float(roc_auc_score(gt_bin, p_occ.cpu().numpy())))

                def run_aligned_drop(score_vec):
                    n_drop = min(int((score_vec > args.shadow_thresh).sum().item()), int(1568 * args.max_drop_frac))
                    if n_drop < 8:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            toks = F.layer_norm(enc(x_occ).float(), (1024,))
                        return tokens_to_mean_and_time8(toks)
                    order = torch.argsort(score_vec, descending=True)
                    idx_drop = torch.sort(order[:n_drop]).values.unsqueeze(0)
                    idx_keep = torch.sort(order[n_drop:]).values.unsqueeze(0)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        z_ctx = enc(x_occ, masks=idx_keep)
                        z_pred = predictor(z_ctx, masks_x=idx_keep, masks_y=idx_drop)
                    # LayerNorm-align BOTH z_ctx and z_pred before scattering!
                    z_ctx_ln = F.layer_norm(z_ctx.float(), (1024,))
                    z_pred_ln = F.layer_norm(z_pred.float(), (1024,))
                    full = torch.zeros((1, 1568, 1024), device=device, dtype=torch.float32)
                    full.scatter_(1, idx_keep.unsqueeze(-1).expand(-1, -1, 1024), z_ctx_ln)
                    full.scatter_(1, idx_drop.unsqueeze(-1).expand(-1, -1, 1024), z_pred_ln)
                    return tokens_to_mean_and_time8(full)

                with torch.autocast("cuda", dtype=torch.bfloat16):
                    toks_b = F.layer_norm(enc(x_occ).float(), (1024,))
                mv, tv = tokens_to_mean_and_time8(toks_b)
                sm["baseline_occ"].append(mv)
                st_map["baseline_occ"].append(tv)

                mv, tv = run_aligned_drop(p_occ)
                sm["shadownet_drop_pred"].append(mv)
                st_map["shadownet_drop_pred"].append(tv)

                mv, tv = run_aligned_drop(gt_tok)
                sm["oracle_drop_pred"].append(mv)
                st_map["oracle_drop_pred"].append(tv)

        b_res = {
            "shadownet_auroc": round(float(np.mean(sn_aucs)), 4),
            "shadownet_occ_drop_frac": round(float(np.mean(sn_drop)), 4),
            "shadownet_clean_fp_frac": round(float(np.mean(sn_fp)), 4),
            "clean": {
                "meanpool_mae": probe_m["test_mae"],
                "time8_mae": probe_t["test_mae"],
            },
            "heldout_occ": {},
        }
        for a in arms:
            pm = probe_m["model"].predict(probe_m["scaler"].transform(np.concatenate(sm[a])))
            pt = probe_t["model"].predict(probe_t["scaler"].transform(np.concatenate(st_map[a])))
            b_res["heldout_occ"][a] = {
                "meanpool_mae": round(float(mean_absolute_error(y_te, pm)), 4),
                "meanpool_r2": round(float(r2_score(y_te, pm)), 4),
                "time8_mae": round(float(mean_absolute_error(y_te, pt)), 4),
                "time8_r2": round(float(r2_score(y_te, pt)), 4),
            }
        all_results[bname] = b_res
        print(json.dumps({bname: b_res}, indent=2), flush=True)
        (out_dir / "results.json").write_text(json.dumps(all_results, indent=2))
        if rt_run is not None:
            rt_run.log(step_idx, metrics={
                f"{bname}_clean_t8": b_res["clean"]["time8_mae"],
                f"{bname}_base_occ_t8": b_res["heldout_occ"]["baseline_occ"]["time8_mae"],
                f"{bname}_sn_occ_t8": b_res["heldout_occ"]["shadownet_drop_pred"]["time8_mae"],
                f"{bname}_ora_occ_t8": b_res["heldout_occ"]["oracle_drop_pred"]["time8_mae"],
            })
        del enc, predictor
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
    print(f"[DONE] E13b finished -> {out_dir / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
