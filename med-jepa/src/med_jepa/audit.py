"""E7: what did the slide-JEPA students lose? (docs/e1-e3-plan.md)

No training. Every E3-style gate run (frozen MedSigLIP in `e3_gate`, the E4, E4b and E5b students
in their own gate folders) cached, per labelled cell, the pooled vector (MedSigLIP's attention
pooling head), the 16 x 16 token grid and the cell's box. The students replaced only the last
blocks and the final norm, so the pooling head is still the frozen tower's. E7 reads those caches
and asks four questions per tower:

    head     does the Herlev pooled drop come from the frozen pooling head reading moved tokens?
             Probes on `meanpool` (the plain mean of the token grid) next to `pooled` and `box`.
    cross    is the student a lossy copy of the frozen tower? Ridge R^2 from student to frozen
             features and from frozen to student, on held-out slides.
    rank     did any features partly collapse? RankMe (exp of the entropy of the normalised
             singular values) of meanpool, box and individual tokens.
    pixels   which image content can still be read out linearly? Ridge R^2 for coarse content
             (the window at 4 x 4, RGB), fine content (high-pass energy on a 4 x 4 grid) and the
             cell box's own fine content and darkness.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

from med_jepa import e3


@dataclass
class AuditConfig:
    output_dir: Path
    runs_dir: Path = Path("runs")
    gates: dict[str, str] = field(
        default_factory=lambda: {
            "frozen": "e3_gate",
            "e4": "e4_gate",
            "e4b": "e4b_gate",
            "e5b": "e5b_gate",
        }
    )
    cric_dir: Path | None = None
    sipakmed_dir: Path | None = None
    herlev_dir: Path | None = None
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    token_sample: int = 100_000
    device: str = "cuda"


def meanpool(tokens: np.ndarray) -> np.ndarray:
    out = np.empty((len(tokens), tokens.shape[-1]), np.float32)
    for s in range(0, len(tokens), 1024):
        out[s : s + 1024] = tokens[s : s + 1024].astype(np.float32).mean(1)
    return out


def features(cache: Path) -> dict[str, np.ndarray]:
    data = dict(np.load(cache))
    return {
        "pooled": data["pooled"],
        "meanpool": meanpool(data["tokens"]),
        "box": e3.box_pool(data["tokens"], data["box"], 16),
        "_tokens": data["tokens"],
    }


def rankme(x: np.ndarray, device: str) -> float:
    """RankMe (Garrido et al. 2023): exp of the entropy of the normalised singular values."""
    t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(device)
    s = torch.linalg.svdvals(t - t.mean(0))
    p = s / s.sum() + 1e-12
    return float(torch.exp(-(p * p.log()).sum()))


def ridge_r2(x: np.ndarray, y: np.ndarray, sides: np.ndarray, device: str) -> dict[str, float]:
    """Ridge from x to y, penalty chosen on validation (side 1), R^2 on test (side 2). R^2 is
    variance-weighted over the output dimensions: 1 - total SSE / total SST."""
    xt = torch.from_numpy(x.astype(np.float32)).to(device).double()
    yt = torch.from_numpy(y.astype(np.float32).reshape(len(y), -1)).to(device).double()
    tr = torch.from_numpy(sides == 0).to(device)
    mx, sx = xt[tr].mean(0), xt[tr].std(0) + 1e-6
    my = yt[tr].mean(0)
    xs, yc = (xt - mx) / sx, yt - my
    gram = xs[tr].T @ xs[tr]
    rhs = xs[tr].T @ yc[tr]
    scale = float(torch.trace(gram)) / gram.shape[0]
    eye = torch.eye(gram.shape[0], device=device, dtype=gram.dtype)

    def r2(w: torch.Tensor, mask: np.ndarray) -> float:
        m = torch.from_numpy(mask).to(device)
        err = (yc[m] - xs[m] @ w).square().sum()
        tot = (yt[m] - yt[m].mean(0)).square().sum()
        return float(1 - err / tot)

    best = None
    for k in (1e-3, 1e-2, 1e-1, 1.0, 10.0):
        w = torch.linalg.solve(gram + k * scale * eye, rhs)
        score = r2(w, sides == 1)
        if best is None or score > best[0]:
            best = (score, k, w)
    assert best is not None
    return {"val_r2": best[0], "penalty": best[1], "r2": r2(best[2], sides == 2)}


def pixel_targets(cells: list[e3.LabelledCell], size: int | None) -> dict[str, np.ndarray]:
    """Per cell: the window at 4 x 4 in RGB (coarse, 48 values), the mean high-pass magnitude of
    the grey window on a 4 x 4 grid (fine, 16), and inside the cell box the high-pass magnitude
    and the darkness (1 - mean grey)."""
    loaded: tuple[Path | None, np.ndarray | None] = (None, None)
    order = sorted(range(len(cells)), key=lambda i: str(cells[i].path))
    out = {k: [None] * len(cells) for k in ("coarse", "fine", "box_fine", "box_dark")}
    for i in order:
        c = cells[i]
        if loaded[0] != c.path:
            loaded = (c.path, np.asarray(Image.open(c.path).convert("RGB")))
        img, frac = e3.window(loaded[1], c, size)  # type: ignore[arg-type]
        pil = Image.fromarray(img)
        grey = np.asarray(pil.convert("L"), np.float32) / 255.0
        blur = np.asarray(pil.convert("L").filter(ImageFilter.GaussianBlur(2)), np.float32) / 255.0
        high = np.abs(grey - blur)
        n = grey.shape[0]
        out["coarse"][i] = (
            np.asarray(pil.resize((4, 4), Image.Resampling.BOX), np.float32).ravel() / 255.0
        )
        out["fine"][i] = high.reshape(4, n // 4, 4, n // 4).mean((1, 3)).ravel()
        x1, y1, x2, y2 = (int(round(v * n)) for v in frac)
        x1, y1 = (int(np.clip(v, 0, n - 1)) for v in (x1, y1))
        x2, y2 = (int(np.clip(v, lo + 1, n)) for v, lo in ((x2, x1), (y2, y1)))
        out["box_fine"][i] = np.array([high[y1:y2, x1:x2].mean()], np.float32)
        out["box_dark"][i] = np.array([1 - grey[y1:y2, x1:x2].mean()], np.float32)
    return {k: np.stack(v).astype(np.float32) for k, v in out.items()}  # type: ignore[arg-type]


def herlev_window(gate: Path) -> int:
    results = json.loads((gate / "results.json").read_text())
    return int(results["herlev_transfer"]["cric_window"])


def head_probes(cfg: AuditConfig, feats: dict, cric: list, herlev: list, sip: list | None) -> dict:
    """Balanced accuracy of the E3 probes on pooled, meanpool and box: CRIC 6 classes, SIPaKMeD 5
    classes, and the Herlev transfer (trained on CRIC, normal against abnormal)."""
    out: dict = {}
    inputs = ("pooled", "meanpool", "box")
    groups: dict = {}
    for name, cells in (("cric", cric), ("sipakmed", sip)):
        if cells is None or name not in feats:
            continue
        labels = sorted({c.label for c in cells})
        y = np.array([labels.index(c.label) for c in cells])
        rows = {}
        for seed in cfg.seeds:
            sides = e3.split([c.slide for c in cells], seed)
            f = {k: feats[name][k] for k in inputs}
            scores = e3.probe(f, y, sides, len(labels), groups, cfg.device)
            rows[seed] = {k: v["balanced_acc"] for k, v in scores.items()}
        out[name] = rows
    if "herlev" in feats and "cric_herlev" in feats:
        a, b = feats["cric_herlev"], feats["herlev"]
        y_train = np.array([int(c.abnormal) for c in cric])
        y_test = np.array([int(c.abnormal) for c in herlev])
        rows = {}
        for seed in cfg.seeds:
            sides = e3.split([c.slide for c in cric], seed)
            row = {}
            for k in inputs:
                best = None
                for decay in (1e-4, 1e-3, 1e-2, 1e-1):
                    m = e3.fit_probe(a[k][sides == 0], y_train[sides == 0], 2, decay, cfg.device)
                    s = e3.metrics(y_train[sides == 1], m(a[k][sides == 1]), 2)["balanced_acc"]
                    if best is None or s > best[0]:
                        best = (s, decay)
                assert best is not None
                m = e3.fit_probe(a[k][sides == 0], y_train[sides == 0], 2, best[1], cfg.device)
                row[k] = e3.metrics(y_test, m(b[k]), 2)["balanced_acc"]
            rows[seed] = row
        out["herlev_transfer"] = rows
    return out


def image_split(n: int, seed: int) -> np.ndarray:
    """Herlev has one cell per image, so its cells are split at random: 60 / 20 / 20."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    sides = np.empty(n, int)
    sides[order[: int(0.6 * n)]] = 0
    sides[order[int(0.6 * n) : int(0.8 * n)]] = 1
    sides[order[int(0.8 * n) :]] = 2
    return sides


def run_audit(cfg: AuditConfig) -> dict:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    results: dict = {"config": json.loads(json.dumps(asdict(cfg), default=str))}
    cric = e3.load_cric(cfg.cric_dir, 80.0) if cfg.cric_dir else None
    sip = e3.load_sipakmed(cfg.sipakmed_dir) if cfg.sipakmed_dir else None
    herlev = e3.load_herlev(cfg.herlev_dir) if cfg.herlev_dir else None
    datasets: dict = {}
    if cric is not None:
        datasets["cric"] = (cric, 512, "cric_w512.npz")
    if sip is not None:
        datasets["sipakmed"] = (sip, 810, "sipakmed_w810.npz")
    if herlev is not None:
        datasets["herlev"] = (herlev, None, "herlev.npz")

    # pixel targets, once per dataset
    pixels = {}
    for name, (cells, size, _) in datasets.items():
        path = cfg.output_dir / f"pixels_{name}.npz"
        if not path.exists():
            print(f"pixel targets: {name}", flush=True)
            np.savez(path, **pixel_targets(cells, size))
        pixels[name] = dict(np.load(path))

    def sides_for(name: str, cells: list, seed: int) -> np.ndarray:
        if name == "herlev":
            return image_split(len(cells), seed)
        return e3.split([c.slide for c in cells], seed)

    frozen: dict = {}
    towers = ["frozen", *(t for t in cfg.gates if t != "frozen")]
    for tower in towers:
        gate = cfg.runs_dir / cfg.gates[tower]
        print(f"tower {tower}: {gate}", flush=True)
        feats: dict = {}
        tower_out: dict = {"rank": {}, "pixels": {}, "cross": {}}
        for name, (cells, _, file) in datasets.items():
            f = features(gate / "cache" / file)
            tokens = f.pop("_tokens")
            rng = np.random.default_rng(0)
            flat = tokens.reshape(-1, tokens.shape[-1])
            pick = rng.choice(len(flat), min(cfg.token_sample, len(flat)), replace=False)
            tower_out["rank"][name] = {
                "meanpool": rankme(f["meanpool"], cfg.device),
                "box": rankme(f["box"], cfg.device),
                "token": rankme(flat[np.sort(pick)].astype(np.float32), cfg.device),
            }
            del tokens, flat
            feats[name] = f
            px: dict = {}
            for target, y in pixels[name].items():
                for inp in ("meanpool", "box"):
                    px[f"{target}/{inp}"] = {
                        s: ridge_r2(f[inp], y, sides_for(name, cells, s), cfg.device)["r2"]
                        for s in cfg.seeds
                    }
            tower_out["pixels"][name] = px
            if tower == "frozen":
                frozen[name] = f
            else:
                cross: dict = {}
                for inp in ("meanpool", "box"):
                    for direction, (src, dst) in {
                        "student_to_frozen": (f[inp], frozen[name][inp]),
                        "frozen_to_student": (frozen[name][inp], f[inp]),
                    }.items():
                        cross[f"{inp}/{direction}"] = {
                            s: ridge_r2(src, dst, sides_for(name, cells, s), cfg.device)["r2"]
                            for s in cfg.seeds
                        }
                tower_out["cross"][name] = cross
        if cric is not None and herlev is not None:
            w = herlev_window(gate)
            feats["cric_herlev"] = (
                feats["cric"] if w == 512 else features(gate / "cache" / f"cric_w{w}.npz")
            )
            feats["cric_herlev"].pop("_tokens", None)
            tower_out["herlev_window"] = w
        tower_out["probes"] = head_probes(cfg, feats, cric or [], herlev or [], sip)
        results[tower] = tower_out
        (cfg.output_dir / "results.json").write_text(json.dumps(results, indent=1, default=str))
    summary = summarize(results)
    (cfg.output_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    for k, (m, s) in summary.items():
        print(f"{k}: {m:.3f} +- {s:.3f}")
    return results


def summarize(results: dict) -> dict:
    """Mean and sd over seeds of every per-seed number; single numbers are reported with sd 0."""
    out: dict = {}

    def walk(prefix: str, node) -> None:
        if isinstance(node, dict) and node and all(str(k).isdigit() for k in node):
            vals = list(node.values())
            if all(isinstance(v, (int, float)) for v in vals):
                out[prefix] = (float(np.mean(vals)), float(np.std(vals)))
                return
            keys = vals[0].keys()
            for k in keys:
                walk(f"{prefix}/{k}", {s: v[k] for s, v in node.items()})
            return
        if isinstance(node, dict):
            for k, v in node.items():
                walk(f"{prefix}/{k}" if prefix else str(k), v)
        elif isinstance(node, (int, float)) and not isinstance(node, bool):
            out[prefix] = (float(node), 0.0)

    for tower, node in results.items():
        if tower != "config":
            walk(tower, node)
    return out
