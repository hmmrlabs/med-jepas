"""E3 gate: does the frozen E1 hidden-cell predictor carry class information on real slides?

For each labelled cell in CRIC, SIPaKMeD and Herlev, a window around the cell is encoded by
frozen MedSigLIP-448 and a linear probe is fitted for the cell's class on four inputs:

    pooled     the window's pooled image vector (no location)
    box        the mean of the window's 16 x 16 tokens inside the cell's box (location, no JEPA)
    predictor  the E1 predictor's output for that box (the JEPA)
    box+pred   box and predictor together

The MedGemma stage of E3 runs only if `predictor` or `box+pred` beats `box` (docs/e1-e3-plan.md).
Windows are cut so that cells have about the pixel size the predictor was trained on (Cx22 cells,
median long side 84 px in a 384 px canvas). Train, validation and test are split by slide.
"""

import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from med_jepa.e1 import E1Config, HiddenCellPredictor, TokenEncoder

CANVAS = 384
CX22_CELL = 84  # median long side of a Cx22 cell, in canvas pixels
CRIC_NORMAL = "Negative for intraepithelial lesion"
HERLEV_NORMAL = {"normal_superficiel", "normal_intermediate", "normal_columnar"}
INPUTS = ("pooled", "box", "box+pooled", "predictor", "box+pred")


@dataclass
class LabelledCell:
    slide: str  # cells of one slide stay on one side of every split
    path: Path
    centre: tuple[float, float]  # x, y in source pixels
    box: tuple[float, float, float, float] | None  # x1, y1, x2, y2 in source pixels, if known
    label: str
    abnormal: bool
    crowded: bool


@dataclass
class E3Config:
    output_dir: Path
    cric_dir: Path | None = None
    sipakmed_dir: Path | None = None
    herlev_dir: Path | None = None
    predictor_dir: Path | None = Path("runs/e1_infonce")  # None: no predictor columns
    tower: Path | None = None  # a slide-JEPA student checkpoint replacing the last blocks (E4)
    encoder: str = "google/medsiglip-448"
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    cric_windows: list[int] = field(default_factory=lambda: [256, 384, 512])
    sipakmed_window: int = 810  # 384 * 177 / 84: SIPaKMeD cells are about 177 px
    crowd_radius: float = 80.0
    grid: int = 16
    device: str = "cuda"


def load_cric(root: Path, radius: float) -> list[LabelledCell]:
    rows = list(csv.DictReader((root / "classifications.csv").open()))
    by_image = defaultdict(list)
    for r in rows:
        by_image[r["image_filename"]].append((float(r["nucleus_x"]), float(r["nucleus_y"])))
    cells = []
    for r in rows:
        x, y = float(r["nucleus_x"]), float(r["nucleus_y"])
        near = sum(np.hypot(x - a, y - b) < radius for a, b in by_image[r["image_filename"]]) - 1
        cells.append(
            LabelledCell(
                slide=f"cric/{r['image_id']}",
                path=root / "images" / r["image_filename"],
                centre=(x, y),
                box=None,
                label=r["bethesda_system"],
                abnormal=r["bethesda_system"] != CRIC_NORMAL,
                crowded=near > 0,
            )
        )
    return cells


def load_sipakmed(root: Path) -> list[LabelledCell]:
    """Cells of SIPaKMeD's multi-cell slides, from their cytoplasm outlines. A slide's cells all
    take its class folder's class."""
    cells = []
    for folder in sorted(root.glob("im_*")):
        label = folder.name.removeprefix("im_")
        for image in sorted(folder.glob("[0-9][0-9][0-9].bmp")):
            boxes = []
            for dat in sorted(folder.glob(f"{image.stem}_cyt*.dat")):
                xy = np.loadtxt(dat, delimiter=",", ndmin=2)
                boxes.append((*xy.min(0), *xy.max(0)))
            for i, b in enumerate(boxes):
                touching = any(
                    j != i and b[0] < o[2] and o[0] < b[2] and b[1] < o[3] and o[1] < b[3]
                    for j, o in enumerate(boxes)
                )
                cells.append(
                    LabelledCell(
                        slide=f"sipakmed/{label}/{image.stem}",
                        path=image,
                        centre=((b[0] + b[2]) / 2, (b[1] + b[3]) / 2),
                        box=tuple(float(v) for v in b),  # type: ignore[arg-type]
                        label=label,
                        abnormal=label in {"Dyskeratotic", "Koilocytotic"},
                        crowded=touching,
                    )
                )
    return cells


def load_herlev(root: Path) -> list[LabelledCell]:
    """Herlev's single cropped cells (the 2005 database). Each image is its own slide."""
    cells = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        for image in sorted(folder.glob("*.BMP")):
            if image.stem.endswith("-d"):
                continue
            w, h = Image.open(image).size
            cells.append(
                LabelledCell(
                    slide=f"herlev/{folder.name}/{image.stem}",
                    path=image,
                    centre=(w / 2, h / 2),
                    box=(0.0, 0.0, float(w), float(h)),
                    label=folder.name,
                    abnormal=folder.name not in HERLEV_NORMAL,
                    crowded=False,
                )
            )
    return cells


def window(
    image: np.ndarray, cell: LabelledCell, size: int | None, canvas: int = CANVAS
) -> tuple[np.ndarray, tuple]:
    """A square window around the cell, resized to the canvas, and the cell's box as fractions of
    it. On a slide the window is shifted to stay inside the image, so a cell near the edge sits
    off-centre rather than next to mirrored copies of real cells. `size=None` is for a single
    cropped cell (Herlev): the window is sized so the crop's long side takes the Cx22 median cell
    size. Wherever the window leaves the image, it is filled with the image's median border
    colour. A cell without a box gets the Cx22 median cell box centred on it."""
    h, w = image.shape[:2]
    side = size or int(round(max(h, w) * CANVAS / CX22_CELL))
    cx, cy = cell.centre
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    if size is not None:
        x0 = min(max(x0, 0), w - side) if side <= w else (w - side) // 2
        y0 = min(max(y0, 0), h - side) if side <= h else (h - side) // 2
    pad = side
    border = np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]])
    padded = np.empty((h + 2 * pad, w + 2 * pad, 3), image.dtype)
    padded[:] = np.median(border, axis=0).astype(image.dtype)
    padded[pad : pad + h, pad : pad + w] = image
    crop = padded[y0 + pad : y0 + pad + side, x0 + pad : x0 + pad + side]
    out = np.asarray(Image.fromarray(crop).resize((canvas, canvas), Image.Resampling.BILINEAR))
    if cell.box is None:
        half = CX22_CELL / CANVAS / 2
        u, v = (cx - x0) / side, (cy - y0) / side
        frac: tuple[float, ...] = (u - half, v - half, u + half, v + half)
    else:
        x1, y1, x2, y2 = cell.box
        frac = tuple(
            float(np.clip(v, 0, 1))
            for v in ((x1 - x0) / side, (y1 - y0) / side, (x2 - x0) / side, (y2 - y0) / side)
        )
    return out, frac


def box_pool(tokens: np.ndarray, boxes: np.ndarray, grid: int) -> np.ndarray:
    """Mean of the grid tokens whose centres fall inside each box (at least the nearest one)."""
    centres = (np.arange(grid) + 0.5) / grid
    out = np.empty((len(tokens), tokens.shape[-1]), np.float32)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        cols = np.nonzero((centres >= x1) & (centres <= x2))[0]
        rows = np.nonzero((centres >= y1) & (centres <= y2))[0]
        if not len(cols):
            cols = np.array([min(grid - 1, int((x1 + x2) / 2 * grid))])
        if not len(rows):
            rows = np.array([min(grid - 1, int((y1 + y2) / 2 * grid))])
        cells = tokens[i].reshape(grid, grid, -1)[np.ix_(rows, cols)]
        out[i] = cells.reshape(-1, tokens.shape[-1]).astype(np.float32).mean(0)
    return out


def encode(cells: list[LabelledCell], size: int | None, encoder: TokenEncoder, cache: Path) -> dict:
    """Pooled vector, box-pooled tokens, raw 16 x 16 tokens and box fractions for every cell."""
    if cache.exists():
        return dict(np.load(cache))
    order = sorted(range(len(cells)), key=lambda i: str(cells[i].path))
    pooled: list[np.ndarray] = [np.empty(0)] * len(cells)
    tokens: list[np.ndarray] = [np.empty(0)] * len(cells)
    boxes: list[tuple[float, ...]] = [()] * len(cells)
    loaded: tuple[Path | None, np.ndarray | None] = (None, None)
    for start in range(0, len(order), 256):
        idx = order[start : start + 256]
        images, fracs = [], []
        for i in idx:
            if loaded[0] != cells[i].path:
                loaded = (cells[i].path, np.asarray(Image.open(cells[i].path).convert("RGB")))
            img, frac = window(loaded[1], cells[i], size)  # type: ignore[arg-type]
            images.append(img)
            fracs.append(frac)
        p, t = encoder(images, tokens=True)
        for k, i in enumerate(idx):
            assert t is not None
            pooled[i], tokens[i], boxes[i] = p[k], t[k], fracs[k]
        print(f"  encoded {min(start + 256, len(order))}/{len(order)}", flush=True)
    data = {
        "pooled": np.stack(pooled).astype(np.float32),
        "tokens": np.stack(tokens),
        "box": np.array(boxes, np.float32),
    }
    np.savez(cache, pooled=data["pooled"], tokens=data["tokens"], box=data["box"])
    return data


@torch.no_grad()
def predict(tokens: np.ndarray, boxes: np.ndarray, weights: Path, dim: int, device: str):
    model = HiddenCellPredictor(dim, dim, E1Config(data_dir=Path("."), output_dir=Path(".")))
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model = model.to(device).eval()
    out = []
    for s in range(0, len(tokens), 512):
        t = torch.from_numpy(tokens[s : s + 512]).to(device)
        b = torch.from_numpy(boxes[s : s + 512]).to(device)
        out.append(model(t, b).float().cpu().numpy())
    return np.concatenate(out)


def split(slides: list[str], seed: int) -> np.ndarray:
    """0 train, 1 validation, 2 test: 60 / 20 / 20 by slide."""
    names = sorted(set(slides))
    rng = np.random.default_rng(seed)
    rng.shuffle(names)
    n = len(names)
    side = {s: (0 if k < 0.6 * n else 1 if k < 0.8 * n else 2) for k, s in enumerate(names)}
    return np.array([side[s] for s in slides])


def fit_probe(x: np.ndarray, y: np.ndarray, classes: int, decay: float, device: str):
    """Class-balanced multinomial logistic regression on standardized inputs."""
    mean, std = x.mean(0), x.std(0) + 1e-6
    xt = torch.from_numpy((x - mean) / std).float().to(device)
    yt = torch.from_numpy(y).long().to(device)
    counts = np.bincount(y, minlength=classes).astype(np.float32)
    weight = torch.from_numpy(counts.sum() / np.maximum(counts, 1) / classes).to(device)
    linear = torch.nn.Linear(x.shape[1], classes).to(device)
    opt = torch.optim.LBFGS(linear.parameters(), lr=1, max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(linear(xt), yt, weight=weight) + decay * linear.weight.square().sum()
        loss.backward()
        return loss

    opt.step(closure)

    def apply(z: np.ndarray) -> np.ndarray:
        zt = torch.from_numpy((z - mean) / std).float().to(device)
        with torch.no_grad():
            return linear(zt).argmax(1).cpu().numpy()

    return apply


def metrics(y: np.ndarray, pred: np.ndarray, classes: int) -> dict[str, float]:
    recalls, f1s = [], []
    for c in range(classes):
        tp = float(((pred == c) & (y == c)).sum())
        if (y == c).sum():
            recalls.append(tp / (y == c).sum())
        p = tp / max(1, (pred == c).sum())
        r = tp / max(1, (y == c).sum())
        f1s.append(0.0 if p + r == 0 else 2 * p * r / (p + r))
    return {"balanced_acc": float(np.mean(recalls)), "macro_f1": float(np.mean(f1s))}


def probe(
    features: dict, y: np.ndarray, sides: np.ndarray, classes: int, groups: dict, device: str
):
    """For each input, pick the weight decay on validation, refit on train, score on test (and on
    each named subset of the test cells)."""
    out = {}
    for name, x in features.items():
        best = None
        for decay in (1e-4, 1e-3, 1e-2, 1e-1):
            model = fit_probe(x[sides == 0], y[sides == 0], classes, decay, device)
            score = metrics(y[sides == 1], model(x[sides == 1]), classes)["balanced_acc"]
            if best is None or score > best[0]:
                best = (score, decay)
        assert best is not None
        model = fit_probe(x[sides == 0], y[sides == 0], classes, best[1], device)
        test = sides == 2
        row = {
            "val_balanced_acc": best[0],
            "decay": best[1],
            **metrics(y[test], model(x[test]), classes),
        }
        for g, mask in groups.items():
            keep = test & mask
            if keep.sum() and len(np.unique(y[keep])) > 1:
                row[g] = metrics(y[keep], model(x[keep]), classes)["balanced_acc"]
        out[name] = row
    return out


def features_for(data: dict, seed: int, cfg: E3Config, dim: int) -> dict[str, np.ndarray]:
    box = box_pool(data["tokens"], data["box"], cfg.grid)
    out = {"pooled": data["pooled"], "box": box, "box+pooled": np.c_[box, data["pooled"]]}
    if cfg.predictor_dir is not None:
        weights = cfg.predictor_dir / f"predictor_seed{seed}.pt"
        pred = predict(data["tokens"], data["box"], weights, dim, cfg.device)
        out.update({"predictor": pred, "box+pred": np.c_[box, pred]})
    return out


def run_gate(cfg: E3Config) -> dict:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    cache = cfg.output_dir / "cache"
    cache.mkdir(exist_ok=True)
    encoder = TokenEncoder(cfg.encoder, cfg.device, cfg.grid)
    if cfg.tower is not None:
        from med_jepa.slide_jepa import load_student

        load_student(encoder.vision, cfg.tower)
    results: dict = {"config": json.loads(json.dumps(asdict(cfg), default=str))}

    datasets = {}
    if cfg.cric_dir:
        datasets["cric"] = (load_cric(cfg.cric_dir, cfg.crowd_radius), cfg.cric_windows)
    if cfg.sipakmed_dir:
        datasets["sipakmed"] = (load_sipakmed(cfg.sipakmed_dir), [cfg.sipakmed_window])
    for name, (cells, sizes) in datasets.items():
        names = sorted({c.label for c in cells})
        y = np.array([names.index(c.label) for c in cells])
        per_slide = defaultdict(set)
        for c in cells:
            per_slide[c.slide].add(c.label)
        results[name] = {
            "cells": len(cells),
            "slides": len(per_slide),
            "classes": dict(Counter(c.label for c in cells)),
            "slides_with_one_class": float(np.mean([len(v) == 1 for v in per_slide.values()])),
            "crowded": float(np.mean([c.crowded for c in cells])),
            "by_window": {},
        }
        groups = {
            "crowded": np.array([c.crowded for c in cells]),
            "isolated": ~np.array([c.crowded for c in cells]),
        }
        for size in sizes:
            print(f"{name}: window {size}", flush=True)
            data = encode(cells, size, encoder, cache / f"{name}_w{size}.npz")
            per_seed = {}
            for seed in cfg.seeds:
                sides = split([c.slide for c in cells], seed)
                feats = features_for(data, seed, cfg, encoder.dim)
                per_seed[seed] = {
                    "multiclass": probe(feats, y, sides, len(names), groups, cfg.device),
                    "abnormal": probe(
                        feats,
                        np.array([int(c.abnormal) for c in cells]),
                        sides,
                        2,
                        groups,
                        cfg.device,
                    ),
                }
                print(
                    json.dumps(
                        {
                            k: round(v["balanced_acc"], 3)
                            for k, v in per_seed[seed]["multiclass"].items()
                        }
                    )
                )
            results[name]["by_window"][size] = per_seed

    if cfg.herlev_dir and cfg.cric_dir:
        results["herlev_transfer"] = herlev_transfer(cfg, encoder, cache, results)
    (cfg.output_dir / "results.json").write_text(json.dumps(results, indent=1))
    return results


def herlev_transfer(cfg: E3Config, encoder: TokenEncoder, cache: Path, results: dict) -> dict:
    """Normal against abnormal: probes trained on CRIC's training slides, tested on all of Herlev.
    CRIC's window is the one with the best mean validation score for the box input."""
    assert cfg.cric_dir is not None and cfg.herlev_dir is not None
    windows = results["cric"]["by_window"]

    def val(size: int) -> float:
        return float(
            np.mean([windows[size][s]["abnormal"]["box"]["val_balanced_acc"] for s in cfg.seeds])
        )

    size = max(windows, key=val)
    cric = load_cric(cfg.cric_dir, cfg.crowd_radius)
    herlev = load_herlev(cfg.herlev_dir)
    train_data = encode(cric, size, encoder, cache / f"cric_w{size}.npz")
    test_data = encode(herlev, None, encoder, cache / "herlev.npz")
    y_train = np.array([int(c.abnormal) for c in cric])
    y_test = np.array([int(c.abnormal) for c in herlev])
    out: dict = {
        "cric_window": size,
        "herlev_cells": len(herlev),
        "herlev_abnormal": float(y_test.mean()),
    }
    for seed in cfg.seeds:
        sides = split([c.slide for c in cric], seed)
        a = features_for(train_data, seed, cfg, encoder.dim)
        b = features_for(test_data, seed, cfg, encoder.dim)
        row = {}
        for name in a:
            best = None
            for decay in (1e-4, 1e-3, 1e-2, 1e-1):
                model = fit_probe(a[name][sides == 0], y_train[sides == 0], 2, decay, cfg.device)
                score = metrics(y_train[sides == 1], model(a[name][sides == 1]), 2)["balanced_acc"]
                if best is None or score > best[0]:
                    best = (score, decay)
            assert best is not None
            model = fit_probe(a[name][sides == 0], y_train[sides == 0], 2, best[1], cfg.device)
            row[name] = metrics(y_test, model(b[name]), 2)
        out[seed] = row
    return out


def summarize(results: dict) -> dict:
    """Mean and sd over seeds of test balanced accuracy, per dataset, window, task and input."""
    out: dict = {}
    for name in ("cric", "sipakmed"):
        if name not in results:
            continue
        for size, per_seed in results[name]["by_window"].items():
            for task in ("multiclass", "abnormal"):
                for inp in INPUTS:
                    if inp not in per_seed[next(iter(per_seed))][task]:
                        continue
                    for key in ("balanced_acc", "val_balanced_acc", "crowded", "isolated"):
                        vals = [per_seed[s][task][inp].get(key) for s in per_seed]
                        vals = [v for v in vals if v is not None]
                        if vals:
                            out[f"{name}/w{size}/{task}/{inp}/{key}"] = (
                                float(np.mean(vals)),
                                float(np.std(vals)),
                            )
    if "herlev_transfer" in results:
        h = results["herlev_transfer"]
        seeds = [s for s in h if re.fullmatch(r"\d+", str(s))]
        for inp in INPUTS:
            if inp not in h[seeds[0]]:
                continue
            vals = [h[s][inp]["balanced_acc"] for s in seeds]
            out[f"herlev_transfer/{inp}/balanced_acc"] = (float(np.mean(vals)), float(np.std(vals)))
    return out
