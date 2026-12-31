#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "av>=14.0.0",
#   "einops",
#   "gdown",
#   "numpy>=2.0.0",
#   "pillow>=11.0.0",
#   "scikit-learn>=1.6.0",
#   "timm",
#   "torch>=2.6.0",
#   "torchvision",
#   "transformers>=4.53.0",
# ]
# ///
"""E9b: frozen video JEPAs (V-JEPA 2, EchoJEPA-L) through E9's splits, frames and probes.

Everything but the encoder comes from e9_baselines.py: the same 16 evenly spaced frames,
plain mean over all patch tokens, ridge / logistic probes and occlusion bank (same seed).
`--limit N` is a preflight on N clips per split (N per class for TEE), with no Runtrack run.
EchoJEPA-L is the authors' public ViT-L trained on MIMIC-IV-Echo; no licence is stated
for the weights themselves.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import e9_baselines as e9  # noqa: E402

VJEPA = "facebook/vjepa2-vitl-fpc64-256"
ECHO = "bowang-lab/echojepa-vitl-mimic"
ECHO_CODE = "77208e1a8521c0e82f79579eebe4b22f46c5ccbd"
ECHO_FILE_ID = "1T_ubAMpDMEByH7V6TJu9iT5Yf9IxlDBB"  # vitl-vmix22m-pt220-c55.pt
ECHO_SHA256 = "c1f43dfb2bac17a8fa15aabee2558e936e3f7e631c33ed369c15f90688adc3e0"


def load_echojepa(work: Path, device: str):
    import gdown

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
    return model.to(device).eval()


class VideoEncoder:
    """One clip in, the mean over all spatio-temporal tokens out."""

    work: Path

    def __init__(self, model_id: str, device: str):
        self.device, self.is_echo = device, model_id == ECHO
        if self.is_echo:
            self.model = load_echojepa(self.work, device)
        else:
            from transformers import AutoModel, AutoVideoProcessor

            self.processor = AutoVideoProcessor.from_pretrained(model_id)
            self.model = AutoModel.from_pretrained(model_id, torch_dtype=torch.float32).to(device).eval()

    @torch.no_grad()
    def encode_clip(self, frames: list[np.ndarray]) -> np.ndarray:
        video = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)  # T, C, H, W
        with torch.autocast(self.device, dtype=torch.bfloat16):
            if self.is_echo:
                x = torch.nn.functional.interpolate(
                    video.to(self.device).float() / 255.0, size=(224, 224), mode="bilinear", antialias=True
                )
                mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
                std = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
                tokens = self.model(((x - mean) / std).permute(1, 0, 2, 3)[None])
            else:
                px = self.processor(video, return_tensors="pt")["pixel_values_videos"].to(self.device)
                tokens = self.model(pixel_values_videos=px, skip_predictor=True).last_hidden_state
        return tokens.float().mean(dim=1)[0].cpu().numpy().astype(np.float32)


def limit_loaders(n: int) -> None:
    dyn, ped, tee = e9.load_echonet_dynamic, e9.load_echonet_pediatric_a4c, e9.load_tee_view
    e9.load_echonet_dynamic = lambda root: {k: v[:n] for k, v in dyn(root).items()}
    e9.load_echonet_pediatric_a4c = lambda root: {k: v[:n] for k, v in ped(root).items()}

    def tee_head(root):
        paths, y = tee(root)
        keep = np.concatenate([np.flatnonzero(y == c)[:n] for c in np.unique(y)])
        return [paths[i] for i in keep], y[keep]

    e9.load_tee_view = tee_head


def run_shuffled(out: Path, limit: int) -> None:
    """E9c: EchoNet-Dynamic with each clip's 16 frames in random order, probes refit on them.

    Both models get the same permutation for the same clip. Features are saved so the
    ordered-clip probes of E9b can also be applied to them.
    """
    root = Path("/var/tmp/jepas-assets/stanford-aimi/echonet-dynamic/unpacked/EchoNet-Dynamic")
    dyn = e9.load_echonet_dynamic(root)
    run = None
    if not limit and e9.runtrack is not None:
        run = e9.runtrack.Client(os.environ["RUNTRACK_URL"]).start(
            project="med-jepa",
            name="e9c_shuffled_frames",
            model="vjepa2-vitl-fpc64-256,echojepa-vitl-mimic",
            config={"frames": 16, "shuffle_seed": 0, "control_run": "3af95851ab3d450b825ab80df66f7425"},
            datasets=["aimi-echonet-dynamic"],
        )
    results = {}
    for step, model_id in enumerate((VJEPA, ECHO), start=1):
        key = model_id.split("/")[-1]
        enc = VideoEncoder(model_id, "cuda")
        ordered = enc.encode_clip
        probe = e9.decode_clip_frames(dyn["TEST"][0][0], 16)
        if np.allclose(ordered(probe), ordered(probe[::-1]), atol=1e-3):
            raise RuntimeError(f"{key}: features ignore frame order")
        rng = np.random.default_rng(0)
        enc.encode_clip = lambda frames: ordered([frames[i] for i in rng.permutation(len(frames))])
        x, y = {}, {}
        for split, rows in dyn.items():
            path = out / "cache" / f"{key}_dyn_{split.lower()}.npy"
            x[split] = e9.extract_or_load_features(enc, [r[0] for r in rows], path, 16)
            y[split] = np.array([r[1] for r in rows], dtype=np.float32)

        def fit(idx):
            r = e9.fit_eval_ridge(x["TRAIN"][idx], y["TRAIN"][idx], x["VAL"], y["VAL"], x["TEST"], y["TEST"])
            return r["test_mae"]

        n = len(y["TRAIN"])
        res = {"dyn_100_mae": fit(np.arange(n))}
        for name, frac in (("5pct", 0.05), ("1pct", 0.01)):
            size = max(20, int(round(n * frac)))
            res[f"dyn_{name}_mae"] = float(
                np.mean([fit(np.random.default_rng(s).choice(n, size=size, replace=False)) for s in (0, 1, 2)])
            )
        results[key] = res
        print(json.dumps({key: res}), flush=True)
        (out / "summary.json").write_text(json.dumps(results, indent=2))
        if run is not None:
            run.log(step, metrics={f"{key}_{k}": v for k, v in res.items()})
        del enc, ordered
        torch.cuda.empty_cache()
    if run is not None:
        run.finish(status="completed")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--shuffle", action="store_true", help="E9c: shuffled frames, Dynamic only")
    args = p.parse_args()

    VideoEncoder.work = Path("/tmp/e9b")
    VideoEncoder.work.mkdir(exist_ok=True)
    e9.MeanpoolVisionEncoder = VideoEncoder
    e9.gcs_sync = lambda *_: print("[gcs] no GCS login in this job; not uploaded", flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("no GPU")
    if args.limit:
        limit_loaders(args.limit)
    if args.shuffle:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        run_shuffled(out, args.limit)
        return
    if args.limit:
        e9.runtrack = None
    elif e9.runtrack is not None:
        client = e9.runtrack.Client

        class JobClient(client):
            def __init__(self, _url):
                super().__init__(os.environ["RUNTRACK_URL"])

            def start(self, **kw):
                return super().start(**(kw | {"name": "e9b_frozen_video_jepa"}))

        e9.runtrack.Client = JobClient

    sys.argv = ["e9_baselines.py", "--models", VJEPA, ECHO, "--output-dir", args.output_dir]
    e9.main()


if __name__ == "__main__":
    main()
