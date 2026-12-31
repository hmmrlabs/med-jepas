"""Do EF readouts fitted on real video follow the phantom's EF?

python evaluate.py --echonet <dir> --phantom <dir> --features <E9b cache dir>

Readout: E9b's mean-pooled features and ridge, refitted without the pilot patients.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import e9_baselines as e9  # noqa: E402
import e9b_video as v  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--echonet", type=Path, required=True)
    p.add_argument("--phantom", type=Path, required=True)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--work", type=Path, default=Path("/tmp/e9b"))
    args = p.parse_args()
    meta = json.loads((args.phantom / "meta.json").read_text())
    patients = sorted({m["patient"] for m in meta.values()})
    dyn = e9.load_echonet_dynamic(args.echonet)
    y = {k: np.array([r[1] for r in rows], np.float32) for k, rows in dyn.items()}
    train_names = [r[0].name for r in dyn["TRAIN"]]
    keep = np.array([n not in patients for n in train_names])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    v.VideoEncoder.work = args.work
    out = {}
    for model_id in (v.ECHO, v.VJEPA):
        key = model_id.split("/")[-1]
        x = {k: np.load(args.features / f"{key}_dyn_{k.lower()}.npy") for k in y}
        fit = e9.fit_eval_ridge(x["TRAIN"][keep], y["TRAIN"][keep], x["VAL"], y["VAL"], x["TEST"], y["TEST"])
        predict = lambda f: fit["model"].predict(fit["scaler"].transform(f))  # noqa: E731
        enc = v.VideoEncoder(model_id, device)
        preds = {}
        for path in sorted(args.phantom.glob("*__*__*.npy")):
            preds[path.stem] = float(predict(enc.encode_clip(list(np.load(path)))[None])[0])
        real = predict(x["TRAIN"][[train_names.index(n) for n in patients]])
        out[key] = {"preds": preds, "real_same_patients": dict(zip(patients, real.tolist()))}
        (args.phantom / "preds.json").write_text(json.dumps(out))
        print(key, "done", flush=True)


if __name__ == "__main__":
    main()
