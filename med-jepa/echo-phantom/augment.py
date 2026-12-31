#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "av>=14.0.0",
#   "einops",
#   "gdown",
#   "matplotlib",
#   "numpy>=2.0.0",
#   "pillow>=11.0.0",
#   "scikit-learn>=1.6.0",
#   "scipy",
#   "timm",
#   "torch>=2.6.0",
#   "torchvision",
#   "transformers>=4.53.0",
# ]
# ///
"""Do heart phantoms help an EF readout when real labels are scarce?

Real-label subsets are E9b's (1% and 5% of EchoNet-Dynamic TRAIN, seeds 0-2). Phantoms are
built only from the patients in the subset, since building one uses that patient's tracings.
Arms: real only (the control), real + synth, real + warp, and phantoms alone. A phantom
clip gets sample weight w in the ridge fit; w=1 is reported, and so is the w picked on the
validation clips (w=0, the control, is one of the choices). `--limit N` is a preflight.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "scripts")]
import build as b  # noqa: E402
import e9_baselines as e9  # noqa: E402
import e9b_video as v  # noqa: E402

ROOT = Path("/var/tmp/jepas-assets/stanford-aimi/echonet-dynamic/unpacked/EchoNet-Dynamic")
ALPHAS = (1.0, 10.0, 100.0, 1e3, 1e4)
WEIGHTS = (0.0, 0.03, 0.1, 0.3, 1.0)
STYLES = ("synth", "warp")


def cases_for(name, row, traces, seed):
    """The traced heart plus three with an EF drawn from 15-75%."""
    frames = {f: b.shape_from_tracing(rows) for f, rows in traces.items()}
    (ed_i, ed), (es_i, es) = sorted(frames.items(), key=lambda kv: -b.volume(kv[1]))
    fps, total = float(row["FPS"]), int(row["NumberOfFrames"])
    period = float(np.clip(abs(es_i - ed_i) / fps / 0.35, 0.6, 1.2))
    ends = [es] + [b.contracted(ed, e) for e in np.random.default_rng(seed).uniform(0.15, 0.75, 3)]
    for k, end in enumerate(ends):
        yield {
            "id": f"{name}__{k}", "tilt": 0, "patient": name, "ed_frame": ed_i, "period": period,
            "ef": float(100 * (1 - b.volume(end) / b.volume(ed))),
            "times": np.linspace(0, total - 1, b.FRAMES, dtype=int) / fps,
            "phases": [b.blend(ed, end, w) for w in np.linspace(0, 1, b.PHASES)],
        }


def clips(case, polys, seed):
    rng = np.random.default_rng(seed)
    tex = (b.noise(rng), b.noise(rng))
    ed = {k: np.asarray(x) for k, x in case["phases"][0].items()}
    real = b.read_frame(ROOT / "Videos" / case["patient"], case["ed_frame"])
    out = {"synth": [], "warp": []}
    for t in case["times"]:
        k = int(round(b.phase_at(t, case["period"]) * (b.PHASES - 1)))
        sh = case["phases"][k] | {"L0": float(ed["L"]), "rmax": float(ed["r"].max())}
        out["synth"].append(b.synth_frame(sh, polys[k], tex))
        out["warp"].append(b.warp_frame(real, ed, {n: np.asarray(x) for n, x in case["phases"][k].items()}))
    return out


def fit(xr, yr, xp, yp, w, val, test):
    """Ridge on real clips plus phantom clips of weight w; alpha picked on validation."""
    if len(xr):
        scaler = StandardScaler().fit(xr)
    else:
        scaler = StandardScaler().fit(xp)
    x = np.concatenate([xr, xp]) if len(xr) else xp
    y = np.concatenate([yr, yp]) if len(xr) else yp
    sw = np.concatenate([np.ones(len(xr)), np.full(len(xp), w)])
    x, xva, xte = scaler.transform(x), scaler.transform(val[0]), scaler.transform(test[0])
    best = None
    for alpha in ALPHAS:
        m = Ridge(alpha=alpha).fit(x, y, sample_weight=sw)
        mae = float(np.abs(m.predict(xva) - val[1]).mean())
        if best is None or mae < best[0]:
            best = (mae, np.abs(m.predict(xte) - test[1]))
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--blender", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    if args.limit:
        v.limit_loaders(args.limit)
    out = args.output_dir
    (out / "cache").mkdir(parents=True, exist_ok=True)
    v.VideoEncoder.work = Path("/tmp/e9b")
    v.VideoEncoder.work.mkdir(exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("no GPU")

    dyn = e9.load_echonet_dynamic(ROOT)
    y = {k: np.array([r[1] for r in rows], np.float32) for k, rows in dyn.items()}
    names = [r[0].name for r in dyn["TRAIN"]]
    n = len(names)
    subsets = {
        (label, s): np.random.default_rng(s).choice(n, size=max(20, int(round(n * frac))), replace=False)
        for label, frac in (("5pct", 0.05), ("1pct", 0.01))
        for s in (0, 1, 2)
    }
    info = {r["FileName"] + ".avi": r for r in csv.DictReader(open(ROOT / "FileList.csv"))}
    traces = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(ROOT / "VolumeTracings.csv")):
        traces[r["FileName"]][int(r["Frame"])].append(r)
    wanted = sorted({names[i] for idx in subsets.values() for i in idx})
    patients = [p_ for p_ in wanted if len(traces[p_]) == 2 and all(len(x) == 21 for x in traces[p_].values())]
    print(f"[phantom] {len(patients)} of {len(wanted)} labelled patients have usable tracings", flush=True)

    run = None
    if not args.limit and e9.runtrack is not None:
        run = e9.runtrack.Client(os.environ["RUNTRACK_URL"]).start(
            project="med-jepa", name="echo_phantom_augment",
            model="vjepa2-vitl-fpc64-256,echojepa-vitl-mimic",
            config={"patients": len(patients), "weights": WEIGHTS, "seeds": [0, 1, 2],
                    "control_run": "3af95851ab3d450b825ab80df66f7425"},
            datasets=["aimi-echonet-dynamic"],
        )

    encoders = {m.split("/")[-1]: v.VideoEncoder(m, "cuda") for m in (v.VJEPA, v.ECHO)}
    real = {
        k: {s: e9.extract_or_load_features(enc, [r[0] for r in rows], out / "cache" / f"{k}_dyn_{s.lower()}.npy", 16)
            for s, rows in dyn.items()}
        for k, enc in encoders.items()
    }

    feats = defaultdict(list)  # (model, style, patient) -> features of its four hearts
    efs = defaultdict(list)
    for start in range(0, len(patients), 100):
        chunk = [c for i, name in enumerate(patients[start:start + 100], start)
                 for c in cases_for(name, info[name], traces[name], 1000 + i)]
        (out / "cases.json").write_text(json.dumps([{k: c[k] for k in ("id", "tilt", "phases")} for c in chunk]))
        subprocess.run([args.blender, "-b", "-P", str(HERE / "slice_blender.py"), "--",
                        str(out / "cases.json"), str(out / "slices.json")],
                       check=True, stdout=subprocess.DEVNULL)
        slices = json.loads((out / "slices.json").read_text())
        for c in chunk:
            frames = clips(c, slices[c["id"]], patients.index(c["patient"]))
            efs[c["patient"]].append(c["ef"])
            for key, enc in encoders.items():
                for style in STYLES:
                    feats[key, style, c["patient"]].append(enc.encode_clip(frames[style]))
        print(f"[phantom] {min(start + 100, len(patients))}/{len(patients)} patients", flush=True)
    (out / "cases.json").unlink()
    (out / "slices.json").unlink()

    results = {}
    for step, key in enumerate(encoders, start=1):
        x = real[key]
        val, test = (x["VAL"], y["VAL"]), (x["TEST"], y["TEST"])
        np.savez(out / "cache" / f"{key}_phantom.npz",
                 **{f"{s}|{p_}": np.stack(feats[key, s, p_]) for s in STYLES for p_ in patients},
                 **{f"ef|{p_}": np.array(efs[p_]) for p_ in patients})
        res = {}
        for label in ("5pct", "1pct"):
            errs = defaultdict(list)
            picked = defaultdict(list)
            for seed in (0, 1, 2):
                idx = subsets[label, seed]
                xr, yr = x["TRAIN"][idx], y["TRAIN"][idx]
                pats = [names[i] for i in idx if names[i] in efs]
                yp = np.concatenate([efs[p_] for p_ in pats]).astype(np.float32)
                control = fit(xr, yr, xr[:0], yr[:0], 0.0, val, test)
                errs["real"].append(control[1])
                for style in STYLES:
                    xp = np.concatenate([np.stack(feats[key, style, p_]) for p_ in pats])
                    tries = {w: fit(xr, yr, xp, yp, w, val, test) if w else control for w in WEIGHTS}
                    w = min(tries, key=lambda k_: tries[k_][0])
                    picked[style].append(w)
                    errs[f"real+{style} w=1"].append(tries[1.0][1])
                    errs[f"real+{style} picked"].append(tries[w][1])
                    errs[f"{style} only"].append(fit(xr[:0], yr[:0], xp, yp, 1.0, val, test)[1])
            res[label] = {}
            boot = np.random.default_rng(0).integers(0, len(y["TEST"]), (2000, len(y["TEST"])))
            for arm, e in errs.items():
                diff = np.mean(e, axis=0) - np.mean(errs["real"], axis=0)
                res[label][arm] = {
                    "mae": float(np.mean(e)), "seed_maes": [float(a.mean()) for a in e],
                    "vs_real": float(diff.mean()),
                    "ci95": np.percentile(diff[boot].mean(1), [2.5, 97.5]).tolist(),
                }
            res[label]["picked_w"] = dict(picked)
        res["predict_train_mean_mae"] = float(np.abs(y["TEST"] - y["TRAIN"].mean()).mean())
        results[key] = res
        print(json.dumps({key: res}), flush=True)
        (out / "summary.json").write_text(json.dumps(results, indent=2))
        if run is not None:
            run.log(step, metrics={f"{key}_{lab}_{arm}".replace(" ", "_").replace("+", "_").replace("=", ""): a["mae"]
                                   for lab in ("5pct", "1pct") for arm, a in res[lab].items() if arm != "picked_w"})
    if run is not None:
        run.finish(status="completed")


if __name__ == "__main__":
    main()
