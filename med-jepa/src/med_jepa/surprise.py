"""E5a: is a cell's surprise, given its surroundings, a better feature than the cell alone?

A slide-JEPA predictor trained on the frozen MedSigLIP tower (`train-slide-jepa --lr-tower 0`)
guesses the tower's tokens in a hidden block from the rest of the window. Here the hidden block
is the cell's own box: the window is encoded once whole (the actual tokens) and once without the
box (the context), as in training, and the predictor guesses the box from the context. Per cell,
on MedSigLIP-448's 32 x 32 token grid at the E3 window sizes:

    box          mean of the tower's tokens in the box (the E3 baseline)
    box+pred     box and the mean predicted token (what context says should be there)
    box+surprise box and the mean of (actual - predicted), layer-normed targets
    box+sqerr    box and the per-dimension squared error, averaged over the box
    box+sqerr_wrong  the same, with the context taken from another slide's window (control)
    err          the mean squared error alone, one number

A linear probe on box+surprise spans nearly the same space as box+pred, so new information has
to show up in the nonlinear inputs (sqerr, err) and must beat the wrong-window control. The
probes, splits and seeds are the E3 gate's (docs/e1-e3-plan.md).
"""

import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from med_jepa import e3
from med_jepa.e1c import SplitTower
from med_jepa.slide_jepa import MaskedPredictor, SlideJepaConfig, gather

INPUTS = ("box", "box+pred", "box+surprise", "box+sqerr", "box+sqerr_wrong", "err")


@dataclass
class SurpriseConfig:
    predictor: Path  # a train-slide-jepa checkpoint with its predictor (lr_tower 0)
    output_dir: Path
    cric_dir: Path | None = None
    sipakmed_dir: Path | None = None
    herlev_dir: Path | None = None
    encoder: str = "google/medsiglip-448"
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    cric_window: int = 512
    sipakmed_window: int = 810
    crowd_radius: float = 80.0
    batch_size: int = 64
    device: str = "cuda"


def box_indices(frac: tuple, n: int) -> np.ndarray:
    """Token indices on the n x n grid whose centres fall inside the box (at least the nearest)."""
    x1, y1, x2, y2 = frac
    centres = (np.arange(n) + 0.5) / n
    cols = np.nonzero((centres >= x1) & (centres <= x2))[0]
    rows = np.nonzero((centres >= y1) & (centres <= y2))[0]
    if not len(cols):
        cols = np.array([min(n - 1, int((x1 + x2) / 2 * n))])
    if not len(rows):
        rows = np.array([min(n - 1, int((y1 + y2) / 2 * n))])
    return (rows[:, None] * n + cols[None, :]).ravel()


class Surprise:
    """The frozen tower and the trained predictor, scoring cells in batches of equal box size."""

    def __init__(self, cfg: SurpriseConfig):
        state = torch.load(cfg.predictor, map_location="cpu")
        self.tower = SplitTower(cfg.encoder, state["unfreeze"], cfg.device)
        self.tower.eval()
        self.dim = self.tower.teacher_norm.normalized_shape[0]
        self.n = self.tower.side // self.tower.embeddings.patch_size
        shape = SlideJepaConfig(output_dir=Path("."), **state["predictor_shape"])
        self.predictor = MaskedPredictor(self.dim, self.n, shape).to(cfg.device).eval()
        self.predictor.load_state_dict(state["predictor"])
        self.residual = state["target"] == "residual"
        self.device = cfg.device

    @torch.no_grad()
    def context(self, emb: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        h = gather(emb, ctx)
        for layer in self.tower.trunk:
            h = layer(h, None)
        return self.tower.tail(h, student=False)

    @torch.no_grad()
    def __call__(self, images: list, partners: list, idx: np.ndarray) -> dict[str, np.ndarray]:
        """Features for windows that share one box size; partners give the wrong context."""
        t = self.tower
        n2 = self.n * self.n
        tgt = torch.from_numpy(idx).to(self.device)
        keep = torch.ones(len(idx), n2, dtype=torch.bool, device=self.device)
        keep.scatter_(1, tgt, False)
        ctx = torch.arange(n2, device=self.device).expand(len(idx), -1)[keep].view(len(idx), -1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
            emb = t.embeddings(t.pixels(images))
            full = emb
            for layer in t.trunk:
                full = layer(full, None)
            tokens = t.tail(full, student=False)
            y = tokens - tokens.mean(1, keepdim=True) if self.residual else tokens
            actual = F.layer_norm(gather(y, tgt).float(), (self.dim,))
            pred = self.predictor(self.context(emb, ctx), ctx, tgt).float()
            wrong_emb = t.embeddings(t.pixels(partners))
            wrong = self.predictor(self.context(wrong_emb, ctx), ctx, tgt).float()
        box = gather(tokens, tgt).float().mean(1)
        sq = (actual - pred).square()
        sq_wrong = (actual - wrong).square()
        out = {
            "box": box,
            "pred": pred.mean(1),
            "surprise": (actual - pred).mean(1),
            "sqerr": sq.mean(1),
            "sqerr_wrong": sq_wrong.mean(1),
            "err": sq.mean((1, 2))[:, None],
            "err_wrong": sq_wrong.mean((1, 2))[:, None],
        }
        return {k: v.cpu().numpy() for k, v in out.items()}


def score(cells: list, size: int | None, model: Surprise, batch: int, seed: int = 0) -> dict:
    """Surprise features for every cell. Each cell's wrong context is a window from another
    slide, chosen at random."""
    rng = np.random.default_rng(seed)
    loaded: dict[Path, np.ndarray] = {}

    def image(path: Path) -> np.ndarray:
        if path not in loaded:
            if len(loaded) > 64:
                loaded.clear()
            loaded[path] = np.asarray(Image.open(path).convert("RGB"))
        return loaded[path]

    order = sorted(range(len(cells)), key=lambda i: str(cells[i].path))
    windows: list = [None] * len(cells)
    boxes: list = [None] * len(cells)
    for i in order:
        windows[i], frac = e3.window(image(cells[i].path), cells[i], size)
        boxes[i] = box_indices(frac, model.n)
    slides = np.array([c.slide for c in cells])
    partner = rng.permutation(len(cells))
    clash = slides[partner] == slides
    while clash.any():
        partner[clash] = rng.integers(0, len(cells), clash.sum())
        clash = slides[partner] == slides
    by_size: dict[int, list[int]] = defaultdict(list)
    for i, b in enumerate(boxes):
        by_size[len(b)].append(i)
    out: dict[str, np.ndarray] = {}
    done = 0
    for k, members in sorted(by_size.items()):
        for s in range(0, len(members), batch):
            idx = members[s : s + batch]
            feats = model(
                [windows[i] for i in idx],
                [windows[partner[i]] for i in idx],
                np.stack([boxes[i] for i in idx]),
            )
            for name, v in feats.items():
                if name not in out:
                    out[name] = np.zeros((len(cells), v.shape[1]), np.float32)
                out[name][idx] = v
            done += len(idx)
        print(f"  scored {done}/{len(cells)} (box of {k} tokens)", flush=True)
    return out


def inputs(f: dict) -> dict[str, np.ndarray]:
    return {
        "box": f["box"],
        "box+pred": np.c_[f["box"], f["pred"]],
        "box+surprise": np.c_[f["box"], f["surprise"]],
        "box+sqerr": np.c_[f["box"], f["sqerr"]],
        "box+sqerr_wrong": np.c_[f["box"], f["sqerr_wrong"]],
        "err": f["err"],
    }


def errors(f: dict, abnormal: np.ndarray) -> dict:
    """Mean error with the right and the wrong context, for normal and abnormal cells."""
    out = {}
    for name, mask in (("normal", ~abnormal), ("abnormal", abnormal)):
        out[name] = {
            "err": float(f["err"][mask].mean()),
            "err_wrong": float(f["err_wrong"][mask].mean()),
        }
    return out


def run_surprise(cfg: SurpriseConfig) -> dict:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    model = Surprise(cfg)
    results: dict = {"config": json.loads(json.dumps(asdict(cfg), default=str))}
    datasets = {}
    if cfg.cric_dir:
        datasets["cric"] = (e3.load_cric(cfg.cric_dir, cfg.crowd_radius), cfg.cric_window)
    if cfg.sipakmed_dir:
        datasets["sipakmed"] = (e3.load_sipakmed(cfg.sipakmed_dir), cfg.sipakmed_window)
    feats = {}
    for name, (cells, size) in datasets.items():
        print(f"{name}: window {size}", flush=True)
        f = score(cells, size, model, cfg.batch_size)
        feats[name] = (cells, f)
        names = sorted({c.label for c in cells})
        y = np.array([names.index(c.label) for c in cells])
        abnormal = np.array([c.abnormal for c in cells])
        groups = {
            "crowded": np.array([c.crowded for c in cells]),
            "isolated": ~np.array([c.crowded for c in cells]),
        }
        results[name] = {
            "window": size,
            "cells": len(cells),
            "classes": dict(Counter(c.label for c in cells)),
            "errors": errors(f, abnormal),
            "by_seed": {},
        }
        for seed in cfg.seeds:
            sides = e3.split([c.slide for c in cells], seed)
            x = inputs(f)
            results[name]["by_seed"][seed] = {
                "multiclass": e3.probe(x, y, sides, len(names), groups, cfg.device),
                "abnormal": e3.probe(x, abnormal.astype(int), sides, 2, groups, cfg.device),
            }
            row = results[name]["by_seed"][seed]["multiclass"]
            print(json.dumps({k: round(v["balanced_acc"], 3) for k, v in row.items()}), flush=True)
        (cfg.output_dir / "results.json").write_text(json.dumps(results, indent=1))

    if cfg.herlev_dir and "cric" in feats:
        # Reported, not judged: Herlev cells are single crops on a flat fill, so they have no
        # real context to be surprising against.
        cric, fc = feats["cric"]
        herlev = e3.load_herlev(cfg.herlev_dir)
        fh = score(herlev, None, model, cfg.batch_size)
        y_train = np.array([int(c.abnormal) for c in cric])
        y_test = np.array([int(c.abnormal) for c in herlev])
        out: dict = {"errors": errors(fh, y_test.astype(bool))}
        a, b = inputs(fc), inputs(fh)
        for seed in cfg.seeds:
            sides = e3.split([c.slide for c in cric], seed)
            row = {}
            for name in a:
                best = None
                for decay in (1e-4, 1e-3, 1e-2, 1e-1):
                    m = e3.fit_probe(a[name][sides == 0], y_train[sides == 0], 2, decay, cfg.device)
                    s = e3.metrics(y_train[sides == 1], m(a[name][sides == 1]), 2)["balanced_acc"]
                    if best is None or s > best[0]:
                        best = (s, decay)
                assert best is not None
                m = e3.fit_probe(a[name][sides == 0], y_train[sides == 0], 2, best[1], cfg.device)
                row[name] = e3.metrics(y_test, m(b[name]), 2)
            out[seed] = row
        results["herlev_transfer"] = out
    (cfg.output_dir / "results.json").write_text(json.dumps(results, indent=1))
    summary = summarize(results)
    (cfg.output_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    for k, v in summary.items():
        if k.endswith("/balanced_acc"):
            print(f"{k}: {v[0]:.3f} +- {v[1]:.3f}", flush=True)
    return results


def summarize(results: dict) -> dict:
    out: dict = {}
    for name in ("cric", "sipakmed"):
        if name not in results:
            continue
        per_seed = results[name]["by_seed"]
        for task in ("multiclass", "abnormal"):
            for inp in INPUTS:
                for key in ("balanced_acc", "val_balanced_acc", "crowded", "isolated"):
                    vals = [per_seed[s][task][inp].get(key) for s in per_seed]
                    vals = [v for v in vals if v is not None]
                    if vals:
                        out[f"{name}/{task}/{inp}/{key}"] = (
                            float(np.mean(vals)),
                            float(np.std(vals)),
                        )
    if "herlev_transfer" in results:
        h = results["herlev_transfer"]
        seeds = [s for s in h if s != "errors"]
        for inp in INPUTS:
            vals = [h[s][inp]["balanced_acc"] for s in seeds]
            out[f"herlev_transfer/{inp}/balanced_acc"] = (float(np.mean(vals)), float(np.std(vals)))
    return out
