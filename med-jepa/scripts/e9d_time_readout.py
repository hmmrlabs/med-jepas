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
"""E9d: keep the video models' time steps in the EF readout, instead of averaging them.

Features are the mean over patches at each of the 8 temporal positions. Readouts:
  mean   average of the 8 (exactly E9b's feature; the control)
  time   all 8 side by side
  range  the average plus the max-minus-min over time
The ridge penalty is picked on the validation clips, and `picked` names the readout with
the lowest validation error. Same splits, frames and occlusion bank as E9.
`--limit N` is a preflight on N clips per split, with no Runtrack run.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
import e9_baselines as e9  # noqa: E402
import e9b_video as v  # noqa: E402

ALPHAS = (1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6)
READOUTS = {
    "mean": lambda x: x.mean(1),
    "time": lambda x: x.reshape(len(x), -1),
    "range": lambda x: np.concatenate([x.mean(1), x.max(1) - x.min(1)], axis=1),
}


class TimeEncoder(v.VideoEncoder):
    """Like VideoEncoder, but averages over patches only: returns 8 x D, flattened."""

    def encode_clip(self, frames):
        hook = {}

        def keep(_module, _inputs, output):
            tokens = output.last_hidden_state if hasattr(output, "last_hidden_state") else output
            hook["x"] = tokens.float().reshape(8, -1, tokens.shape[-1]).mean(1)

        handle = self.model.register_forward_hook(keep, with_kwargs=False)
        try:
            mean = super().encode_clip(frames)
        finally:
            handle.remove()
        x = hook["x"].cpu().numpy().astype(np.float32)
        if not np.allclose(x.mean(0), mean, atol=1e-2):
            raise RuntimeError("per-time features do not average to E9b's feature")
        return x.reshape(-1)


def fit(xtr, ytr, xva, yva):
    scaler = StandardScaler().fit(xtr)
    xtr, xva_s = scaler.transform(xtr), scaler.transform(xva)
    best = None
    for alpha in ALPHAS:
        model = Ridge(alpha=alpha).fit(xtr, ytr)
        mae = float(mean_absolute_error(yva, model.predict(xva_s)))
        if best is None or mae < best[0]:
            best = (mae, alpha, model)
    return best[0], best[1], lambda x: best[2].predict(scaler.transform(x))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    if args.limit:
        v.limit_loaders(args.limit)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    TimeEncoder.work = Path("/tmp/e9b")
    TimeEncoder.work.mkdir(exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("no GPU")

    root = Path("/var/tmp/jepas-assets/stanford-aimi")
    sets = {
        "dyn": e9.load_echonet_dynamic(root / "echonet-dynamic/unpacked/EchoNet-Dynamic"),
        "ped": e9.load_echonet_pediatric_a4c(root / "echonet-pediatric/raw/pediatric_echo_avi/A4C"),
    }
    bank = e9.load_us_aug_bank(Path("/var/tmp/jepas-assets/blender-us-aug/v1"))
    if not bank:
        raise RuntimeError("occlusion bank missing")

    run = None
    if not args.limit and e9.runtrack is not None:
        run = e9.runtrack.Client(os.environ["RUNTRACK_URL"]).start(
            project="med-jepa",
            name=args.name,
            model=",".join(m.split("/")[-1] for m in args.models),
            config={"frames": 16, "readouts": list(READOUTS), "control_run": "3af95851ab3d450b825ab80df66f7425"},
            datasets=["aimi-echonet-dynamic", "aimi-echonet-pediatric"],
        )

    results = {}
    for step, model_id in enumerate(args.models, start=1):
        key = model_id.split("/")[-1]
        enc = TimeEncoder(model_id, "cuda")

        def features(name, rows, **kw):
            path = out / "cache" / f"{key}_{name}.npy"
            flat = e9.extract_or_load_features(enc, [r[0] for r in rows], path, 16, **kw)
            return flat.reshape(len(rows), 8, -1), np.array([r[1] for r in rows], np.float32)

        data = {(d, s): features(f"{d}_{s.lower()}", rows) for d, splits in sets.items() for s, rows in splits.items()}
        occ = features("dyn_test_us_occ", sets["dyn"]["TEST"], aug_bank=bank, seed=99)
        res = {}
        for name, pool in READOUTS.items():
            x = {k: (pool(a), y) for k, (a, y) in data.items()}
            val, alpha, predict = fit(*x["dyn", "TRAIN"], *x["dyn", "VAL"])
            test, ytest = x["dyn", "TEST"]
            r = {
                "val_mae": val,
                "alpha": alpha,
                "dyn_100_mae": float(mean_absolute_error(ytest, predict(test))),
                "dyn_occ_mae": float(mean_absolute_error(ytest, predict(pool(occ[0])))),
            }
            xtr, ytr = x["dyn", "TRAIN"]
            for label, frac in (("5pct", 0.05), ("1pct", 0.01)):
                maes = []
                for seed in (0, 1, 2):
                    idx = np.random.default_rng(seed).choice(len(ytr), max(20, round(len(ytr) * frac)), replace=False)
                    _, _, pr = fit(xtr[idx], ytr[idx], *x["dyn", "VAL"])
                    maes.append(float(mean_absolute_error(ytest, pr(test))))
                r[f"dyn_{label}_mae"] = float(np.mean(maes))
            _, _, pr = fit(*x["ped", "TRAIN"], *x["ped", "VAL"])
            r["ped_mae"] = float(mean_absolute_error(x["ped", "TEST"][1], pr(x["ped", "TEST"][0])))
            res[name] = r
            print(json.dumps({key: {name: r}}), flush=True)
        picked = min(res, key=lambda n: res[n]["val_mae"])
        results[key] = {"picked": picked, **res}
        print(f"[e9d] {key}: validation picks '{picked}'", flush=True)
        (out / "summary.json").write_text(json.dumps(results, indent=2))
        if run is not None:
            run.log(step, metrics={f"{key}_{n}_{k}": val for n, r in res.items() for k, val in r.items() if k != "alpha"})
        del enc
        torch.cuda.empty_cache()
    if run is not None:
        run.finish(status="completed")


if __name__ == "__main__":
    main()
