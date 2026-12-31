"""Pilot heart phantoms from EchoNet-Dynamic tracings, sliced in Blender into ultrasound-like clips.

python build.py --echonet <EchoNet-Dynamic dir> --blender <blender binary> --out <dir>

TRAIN patients only. The ventricle is a stack of circles centred on each traced chord, so the
in-plane slice reproduces the tracing; everything out of plane is an assumption.
Two looks: `synth` (all synthetic speckle) and `warp` (the patient's real end-diastolic
frame deformed to follow the phantom). Outputs are derived from Stanford AIMI data:
non-commercial, approved users only.
"""

import argparse
import csv
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import av
import numpy as np
from matplotlib.path import Path as Poly
from scipy.ndimage import gaussian_filter, map_coordinates

N, H, PHASES, FRAMES = 40, 112, 21, 16
YY, XX = np.mgrid[0:H, 0:H].astype(float)


def shape_from_tracing(rows):
    pts = np.array([[float(r[k]) for k in ("X1", "Y1", "X2", "Y2")] for r in rows])
    p0, p1 = pts[0, :2], pts[0, 2:]
    if p0[1] > p1[1]:
        p0, p1 = p1, p0
    length = np.linalg.norm(p1 - p0)
    a = (p1 - p0) / length
    n = np.array([a[1], -a[0]])
    n = n if n[0] > 0 else -n
    mid = (pts[1:, :2] + pts[1:, 2:]) / 2
    s, c = (mid - p0) @ a, (mid - p0) @ n
    r = np.linalg.norm(pts[1:, 2:] - pts[1:, :2], axis=1) / 2
    order = np.argsort(s)
    s = np.concatenate([[0], s[order], [length]])
    r = np.concatenate([[0.5], r[order], [r[order][-1]]])
    c = np.concatenate([[0], c[order], [c[order][-1]]])
    f = np.linspace(0, length, N)
    return {"p0": p0, "a": a, "L": length, "r": np.interp(f, s, r), "c": np.interp(f, s, c)}


def volume(sh):
    return np.pi * np.trapezoid(sh["r"] ** 2, dx=sh["L"] / (N - 1))


def contracted(ed, ef):
    """End-systole with a chosen EF: the apex stays put, the base and walls move in."""
    length = ed["L"] * (1 - 0.15 * ef / 0.6)
    es = dict(ed, L=length, r=ed["r"] * np.sqrt((1 - ef) * ed["L"] / length))
    assert abs(1 - volume(es) / volume(ed) - ef) < 1e-6
    return es


def blend(ed, es, w):
    out = {k: (1 - w) * ed[k] + w * es[k] for k in ed}
    out["a"] = out["a"] / np.linalg.norm(out["a"])
    return {k: np.asarray(v).tolist() for k, v in out.items()}


def phase_at(t, period):
    frac = (t / period) % 1
    if frac < 0.35:
        return (1 - np.cos(np.pi * frac / 0.35)) / 2
    return (1 + np.cos(np.pi * (frac - 0.35) / 0.65)) / 2


def noise(rng):
    return np.abs(rng.normal(size=(256, 256)) + 1j * rng.normal(size=(256, 256))) / 1.25


def sector():
    dx, dy = XX - 56, YY + 4
    return (np.abs(np.arctan2(dx, dy)) < np.pi / 4) & (np.hypot(dx, dy) < 112)


def synth_frame(sh, polys, seeds):
    tex, static = seeds
    pix = np.c_[XX.ravel(), YY.ravel()]
    inner = Poly(polys["inner"]).contains_points(pix).reshape(H, H)
    outer = Poly(polys["outer"]).contains_points(pix).reshape(H, H)
    p0, a = np.array(sh["p0"]), np.array(sh["a"])
    n = np.array([a[1], -a[0]])
    n = n if n[0] > 0 else -n
    s = (XX - p0[0]) * a[0] + (YY - p0[1]) * a[1]
    u = (XX - p0[0]) * n[0] + (YY - p0[1]) * n[1]
    f = np.clip(s / sh["L"], 0, 1)
    grid = np.linspace(0, 1, N)
    r, c = np.interp(f, grid, sh["r"]), np.interp(f, grid, sh["c"])

    echo = np.full((H, H), 0.12)
    # Static neighbours so it reads as a four-chamber view: left atrium below, right ventricle beside.
    base = p0 + a * sh["L0"]
    for centre, rx, ry in ((base + a * 15, 13, 13), (p0 + a * sh["L0"] * 0.65 - n * (sh["rmax"] + 18), 9, 22)):
        d = ((XX - centre[0]) / rx) ** 2 + ((YY - centre[1]) / ry) ** 2
        echo[d < 1.6] = 0.35
        echo[d < 1.0] = 0.025
    echo[outer] = 0.45
    echo[inner] = 0.025
    echo[(np.abs(s - sh["L"]) < 1.0) & (np.abs(u - c) < r)] = 0.45  # mitral valve

    # Speckle is looked up in wall coordinates so it moves with the muscle.
    moving = map_coordinates(tex, [f * 70, (u - c) / np.maximum(r, 1) * 14 + 128], order=1, mode="wrap")
    speckle = np.where(outer, moving, static[:H, :H])
    img = echo * speckle
    soft = gaussian_filter(img, (0.5, 0.7))
    wide = gaussian_filter(img, (0.6, 1.8))
    depth = YY / H
    img = soft * (1 - depth) + wide * depth
    img = np.clip((20 * np.log10(img + 1e-3) + 28) / 32, 0, 1) * sector()
    return (np.repeat(img[..., None], 3, axis=2) * 255).astype(np.uint8)


def warp_frame(real, ed, sh):
    """Pull pixels from the real end-diastolic frame so its ventricle takes shape `sh`."""
    p0, a = np.array(sh["p0"]), np.array(sh["a"])
    n = np.array([a[1], -a[0]])
    n = n if n[0] > 0 else -n
    s = (XX - p0[0]) * a[0] + (YY - p0[1]) * a[1]
    u = (XX - p0[0]) * n[0] + (YY - p0[1]) * n[1]
    f = np.clip(s / sh["L"], 0, 1)
    grid = np.linspace(0, 1, N)
    r, c = np.interp(f, grid, sh["r"]), np.interp(f, grid, sh["c"])
    red, ced = np.interp(f, grid, ed["r"]), np.interp(f, grid, ed["c"])
    d = u - c
    inside = np.abs(d) < r
    fade = np.exp(-np.maximum(np.abs(d) - r, 0) / 12)
    u_src = np.where(inside, ced + d * red / np.maximum(r, 0.5), u + (np.sign(d) * (red - r) + ced - c) * fade)
    beyond = np.maximum(s - sh["L"], 0)
    s_src = np.where(s < sh["L"], s * ed["L"] / sh["L"], s + (ed["L"] - sh["L"]) * np.exp(-beyond / 20))
    src = ed["p0"][:, None, None] + ed["a"][:, None, None] * s_src
    n_ed = np.array([ed["a"][1], -ed["a"][0]])
    n_ed = n_ed if n_ed[0] > 0 else -n_ed
    src = src + n_ed[:, None, None] * u_src
    out = map_coordinates(real.astype(float), [src[1], src[0]], order=1, mode="nearest")
    return (np.repeat(out[..., None], 3, axis=2)).clip(0, 255).astype(np.uint8)


def read_frame(path, index):
    with av.open(str(path)) as box:
        for i, fr in enumerate(box.decode(video=0)):
            if i == index:
                return fr.to_ndarray(format="gray")
    raise IndexError(index)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--echonet", type=Path, required=True)
    p.add_argument("--blender", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--patients", type=int, default=20)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    info = {r["FileName"] + ".avi": r for r in csv.DictReader(open(args.echonet / "FileList.csv"))}
    traces = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(args.echonet / "VolumeTracings.csv")):
        traces[r["FileName"]][int(r["Frame"])].append(r)
    usable = sorted(
        (float(info[k]["EF"]), k) for k, v in traces.items()
        if k in info and info[k]["Split"] == "TRAIN" and len(v) == 2 and all(len(x) == 21 for x in v.values())
    )
    # Evenly spaced through the EF range, leaving out the extreme 5% at each end.
    picks = [usable[int(q * (len(usable) - 1))][1] for q in np.linspace(0.05, 0.95, args.patients)]

    cases, meta = [], {}
    for name in picks:
        frames = {f: shape_from_tracing(rows) for f, rows in traces[name].items()}
        (ed_i, ed), (es_i, es) = sorted(frames.items(), key=lambda kv: -volume(kv[1]))
        fps, total = float(info[name]["FPS"]), int(info[name]["NumberOfFrames"])
        period = float(np.clip(abs(es_i - ed_i) / fps / 0.35, 0.6, 1.2))
        variants = {f"ef{int(e * 100)}": (contracted(ed, e), 0) for e in (0.25, 0.45, 0.65)}
        variants["traced"] = (es, 0)
        variants["tilted"] = (es, 25)
        for v, (end, tilt) in variants.items():
            cid = f"{name[:-4]}__{v}"
            cases.append({"id": cid, "tilt": tilt, "phases": [blend(ed, end, w) for w in np.linspace(0, 1, PHASES)]})
            meta[cid] = {
                "patient": name, "variant": v, "label_ef": float(info[name]["EF"]),
                "phantom_ef": float(100 * (1 - volume(end) / volume(ed))), "period_s": period,
                "times": (np.linspace(0, total - 1, FRAMES, dtype=int) / fps).tolist(), "ed_frame": ed_i,
            }
    (args.out / "cases.json").write_text(json.dumps(cases))
    subprocess.run(
        [args.blender, "-b", "-P", str(Path(__file__).with_name("slice_blender.py")), "--",
         str(args.out / "cases.json"), str(args.out / "slices.json")],
        check=True, stdout=subprocess.DEVNULL,
    )
    slices = json.loads((args.out / "slices.json").read_text())

    for case in cases:
        cid, m = case["id"], meta[case["id"]]
        rng = np.random.default_rng(picks.index(m["patient"]))
        seeds = (noise(rng), noise(rng))
        ed = {k: np.asarray(v) for k, v in case["phases"][0].items()}
        real = read_frame(args.echonet / "Videos" / m["patient"], m["ed_frame"])
        synth, warp = [], []
        for t in m["times"]:
            k = int(round(phase_at(t, m["period_s"]) * (PHASES - 1)))
            sh = case["phases"][k] | {"L0": float(ed["L"]), "rmax": float(ed["r"].max())}
            synth.append(synth_frame(sh, slices[cid][k], seeds))
            if m["variant"] != "tilted":  # a real frame holds no out-of-plane views
                warp.append(warp_frame(real, ed, {k_: np.asarray(v) for k_, v in case["phases"][k].items()}))
        np.save(args.out / f"{cid}__synth.npy", np.stack(synth))
        if warp:
            np.save(args.out / f"{cid}__warp.npy", np.stack(warp))
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1))
    traced = [m for m in meta.values() if m["variant"] == "traced"]
    print(len(cases), "cases; traced phantom EF vs labelled EF r =",
          np.corrcoef([m["phantom_ef"] for m in traced], [m["label_ef"] for m in traced])[0, 1].round(3),
          "MAE", np.mean([abs(m["phantom_ef"] - m["label_ef"]) for m in traced]).round(2))


if __name__ == "__main__":
    main()
