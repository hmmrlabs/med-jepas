"""E4 arm 1: an I-JEPA on real, unlabelled Pap slides, training MedSigLIP's last blocks
(docs/e1-e3-plan.md).

Windows of 256 to 810 source px are cut from CCEDD slides and from the CRIC and SIPaKMeD slides
that no E3 seed tests on, and resized to the 384 px canvas the E3 gate uses. Per window, on the
32 x 32 patch grid of MedSigLIP-448:

    context  one large block (85 to 100% of the window) minus 4 target blocks
    targets  4 blocks of 15 to 20% of the window each, aspect 0.75 to 1.5 (as in I-JEPA)

The student (frozen trunk, trainable copy of the last K blocks) reads only the context tokens.
A narrow predictor reads the student's context tokens plus mask tokens at the target positions
and predicts the frozen original tower's layer-normed tokens there. Since the targets come from
the frozen tower, there is no EMA and no collapse. A light guardrail keeps the student's tokens
on the full window near the frozen tower's, so it stays usable for the box token in MedGemma.
"""

import json
import math
import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from med_jepa import e3
from med_jepa.e1c import SplitTower, guard
from med_jepa.tracking import PROJECT, source


@dataclass
class SlideJepaConfig:
    output_dir: Path
    ccedd_dir: Path | None = None  # folder of CCEDD png slides
    cric_dir: Path | None = None
    sipakmed_dir: Path | None = None
    encoder: str = "google/medsiglip-448"
    unfreeze: int = 4
    steps: int = 3000
    batch_size: int = 32
    lr_tower: float = 3e-5
    lr_predictor: float = 3e-4
    guard_weight: float = 0.1
    min_side: int = 256
    max_side: int = 810
    width: int = 384
    depth: int = 6
    heads: int = 6
    targets: int = 4
    target_scale: tuple[float, float] = (0.15, 0.2)
    # "tokens": the frozen tower's tokens; "residual": minus the window's mean token, so the
    # global part shared by every token cannot be copied from the context (E4b)
    target: str = "tokens"
    # "mse" on layer-normed targets, or "barlow": Barlow Twins between predicted and target
    # tokens (each dimension standardized over the batch's target tokens), divided by the
    # dimension so learning rates mean the same as with MSE (E5b)
    loss: str = "mse"
    barlow_lambda: float = 0.005
    context_scale: tuple[float, float] = (0.85, 1.0)
    exclude_seeds: tuple[int, ...] = (0, 1, 2)  # E3 seeds whose test slides are held out
    log_every: int = 50
    seed: int = 0
    device: str = "cuda"


def load_student(vision: Any, path: Path) -> None:
    """Load a slide-JEPA student into a MedSigLIP vision model (last K blocks and final norm)."""
    state = torch.load(path, map_location="cpu")
    k = state["unfreeze"]
    nn.ModuleList(vision.encoder.layers[-k:]).load_state_dict(state["student"])
    vision.post_layernorm.load_state_dict(state["student_norm"])


def pretraining_slides(cfg: SlideJepaConfig) -> tuple[list[Path], dict]:
    """CCEDD slides, plus CRIC and SIPaKMeD slides outside every excluded seed's test split."""
    paths: list[Path] = []
    counts: dict = {}
    if cfg.ccedd_dir:
        found = sorted(cfg.ccedd_dir.glob("*.png"))
        paths += found
        counts["ccedd"] = len(found)
    labelled = []
    if cfg.cric_dir:
        labelled.append(("cric", e3.load_cric(cfg.cric_dir, 80.0)))
    if cfg.sipakmed_dir:
        labelled.append(("sipakmed", e3.load_sipakmed(cfg.sipakmed_dir)))
    for name, cells in labelled:
        slides = [c.slide for c in cells]
        held = set()
        for seed in cfg.exclude_seeds:
            sides = e3.split(slides, seed)
            held |= {s for s, side in zip(slides, sides, strict=True) if side == 2}
        keep = sorted({str(c.path) for c in cells if c.slide not in held})
        paths += [Path(p) for p in keep]
        counts[name] = {"kept": len(keep), "held_out": len(held)}
    return paths, counts


def block(rng: np.random.Generator, n: int, scale: tuple, aspect: tuple) -> np.ndarray:
    """A random rectangle of the n x n grid as a boolean mask."""
    area = rng.uniform(*scale) * n * n
    ratio = math.exp(rng.uniform(math.log(aspect[0]), math.log(aspect[1])))
    h = int(np.clip(round(math.sqrt(area * ratio)), 1, n))
    w = int(np.clip(round(math.sqrt(area / ratio)), 1, n))
    top, left = rng.integers(0, n - h + 1), rng.integers(0, n - w + 1)
    mask = np.zeros((n, n), bool)
    mask[top : top + h, left : left + w] = True
    return mask


def masks(
    rng: np.random.Generator, batch: int, n: int, cfg: SlideJepaConfig
) -> tuple[torch.Tensor, torch.Tensor]:
    """Context and target token indices per window, truncated to the batch minimum (I-JEPA)."""
    contexts, targets = [], []
    for _ in range(batch):
        target = np.zeros((n, n), bool)
        for _ in range(cfg.targets):
            target |= block(rng, n, cfg.target_scale, (0.75, 1.5))
        context = block(rng, n, cfg.context_scale, (1.0, 1.0)) & ~target
        if context.sum() < 16:  # keep some context in the rare case the targets cover it
            context = ~target
        contexts.append(rng.permutation(np.flatnonzero(context)))
        targets.append(rng.permutation(np.flatnonzero(target)))
    nc = min(len(c) for c in contexts)
    nt = min(len(t) for t in targets)
    return (
        torch.from_numpy(np.stack([np.sort(c[:nc]) for c in contexts])),
        torch.from_numpy(np.stack([np.sort(t[:nt]) for t in targets])),
    )


def sincos(n: int, dim: int) -> torch.Tensor:
    """Fixed 2D sine-cosine position table for an n x n grid."""
    quarter = dim // 4
    freq = 1.0 / (10000 ** (torch.arange(quarter) / quarter))
    ys, xs = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    parts = []
    for coord in (ys.flatten(), xs.flatten()):
        angle = coord[:, None].float() * freq[None]
        parts += [angle.sin(), angle.cos()]
    return torch.cat(parts, 1)


class MaskedPredictor(nn.Module):
    """I-JEPA's narrow predictor: context tokens plus mask tokens at the target positions."""

    def __init__(self, dim: int, n: int, cfg: SlideJepaConfig):
        super().__init__()
        self.inp = nn.Linear(dim, cfg.width)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, cfg.width))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.pos: torch.Tensor
        self.register_buffer("pos", sincos(n, cfg.width)[None], persistent=False)
        layer = nn.TransformerEncoderLayer(
            cfg.width,
            cfg.heads,
            4 * cfg.width,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, cfg.depth)
        self.norm = nn.LayerNorm(cfg.width)
        self.out = nn.Linear(cfg.width, dim)

    def forward(self, context: torch.Tensor, ctx_idx: torch.Tensor, tgt_idx: torch.Tensor):
        pos = self.pos.expand(len(context), -1, -1)
        x = self.inp(context) + gather(pos, ctx_idx)
        q = self.mask_token.expand(len(context), tgt_idx.shape[1], -1) + gather(pos, tgt_idx)
        h = self.blocks(torch.cat([x, q], 1))
        return self.out(self.norm(h[:, x.shape[1] :]))


def barlow(pred: torch.Tensor, target: torch.Tensor, lam: float) -> torch.Tensor:
    """Barlow Twins loss between predicted and target tokens, in float32, per dimension."""
    dim = pred.shape[-1]
    p, t = pred.reshape(-1, dim).float(), target.reshape(-1, dim).float()
    p = (p - p.mean(0)) / (p.std(0) + 1e-5)
    t = (t - t.mean(0)) / (t.std(0) + 1e-5)
    c = p.T @ t / len(p)
    diag = c.diagonal()
    on = (1 - diag).square().sum()
    off = c.square().sum() - diag.square().sum()
    return (on + lam * off) / dim


def gather(tokens: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    return torch.gather(tokens, 1, idx[..., None].expand(-1, -1, tokens.shape[-1]))


class Windows:
    """Random windows from slides held in memory."""

    def __init__(self, paths: list[Path], cfg: SlideJepaConfig):
        with ThreadPoolExecutor(16) as pool:
            self.slides = list(pool.map(lambda p: np.asarray(Image.open(p).convert("RGB")), paths))
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)

    def __call__(self, batch: int) -> list[np.ndarray]:
        out = []
        lo, hi = math.log(self.cfg.min_side), math.log(self.cfg.max_side)
        for _ in range(batch):
            slide = self.slides[self.rng.integers(len(self.slides))]
            h, w = slide.shape[:2]
            side = min(int(math.exp(self.rng.uniform(lo, hi))), h, w)
            y, x = self.rng.integers(0, h - side + 1), self.rng.integers(0, w - side + 1)
            image = Image.fromarray(slide[y : y + side, x : x + side])
            crop = np.asarray(image.resize((e3.CANVAS, e3.CANVAS), Image.Resampling.BILINEAR))
            crop = np.rot90(crop, int(self.rng.integers(4)))
            if self.rng.random() < 0.5:
                crop = crop[:, ::-1]
            out.append(np.ascontiguousarray(crop))
        return out


def train(cfg: SlideJepaConfig, log) -> tuple[SplitTower, MaskedPredictor, dict]:
    device = cfg.device
    torch.manual_seed(cfg.seed)
    paths, counts = pretraining_slides(cfg)
    print(f"pretraining slides: {len(paths)} {json.dumps(counts)}", flush=True)
    windows = Windows(paths, cfg)
    tower = SplitTower(cfg.encoder, cfg.unfreeze, device)
    dim = tower.teacher_norm.normalized_shape[0]
    n = tower.side // tower.embeddings.patch_size
    predictor = MaskedPredictor(dim, n, cfg).to(device)
    rng = np.random.default_rng(cfg.seed + 1)
    student = [*tower.student.parameters(), *tower.student_norm.parameters()]
    groups: list[dict[str, Any]] = [{"params": predictor.parameters(), "lr": cfg.lr_predictor}]
    lrs = [cfg.lr_predictor]
    if cfg.lr_tower > 0:
        groups.insert(0, {"params": student, "lr": cfg.lr_tower})
        lrs.insert(0, cfg.lr_tower)
    else:  # predictor only: the student stays an exact copy of the frozen tower
        for p in student:
            p.requires_grad_(False)
    opt = torch.optim.AdamW(groups, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        lrs,
        total_steps=cfg.steps,
        pct_start=max(0.05, 3 / cfg.steps),
    )
    history: dict[str, list[float]] = {"jepa": [], "mse": [], "guard": []}
    t0 = time.time()
    for step in range(1, cfg.steps + 1):
        x = tower.pixels(windows(cfg.batch_size))
        ctx_idx, tgt_idx = (t.to(device) for t in masks(rng, len(x), n, cfg))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            with torch.no_grad():
                emb = tower.embeddings(x)
                full = emb
                for layer in tower.trunk:
                    full = layer(full, None)
                teacher = tower.tail(full, student=False)
                if cfg.target == "residual":
                    teacher_y = teacher - teacher.mean(1, keepdim=True)
                else:
                    teacher_y = teacher
                y = F.layer_norm(gather(teacher_y, tgt_idx).float(), (dim,))
                h = gather(emb, ctx_idx)
                for layer in tower.trunk:
                    h = layer(h, None)
            context = tower.tail(h, student=True)
            pred = predictor(context, ctx_idx, tgt_idx)
            if cfg.guard_weight > 0:
                g = guard(tower.tail(full, student=True), teacher)
            else:
                g = torch.zeros((), device=device)
        pred = pred.float()
        mse = F.mse_loss(pred, y)
        loss_jepa = barlow(pred, y, cfg.barlow_lambda) if cfg.loss == "barlow" else mse
        loss = loss_jepa + cfg.guard_weight * g
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for grp in opt.param_groups for p in grp["params"]], 1.0)
        opt.step()
        sched.step()
        history["jepa"].append(float(loss_jepa.detach()))
        history["mse"].append(float(mse.detach()))
        history["guard"].append(float(g.detach()))
        if step % cfg.log_every == 0 or step == cfg.steps:
            recent = {k: float(np.mean(v[-cfg.log_every :])) for k, v in history.items()}
            log(step, {f"train/{k}": v for k, v in recent.items()})
            print(
                f"step {step}/{cfg.steps} "
                + " ".join(f"{k} {v:.4f}" for k, v in recent.items())
                + f" ({step / (time.time() - t0):.2f} steps/s)",
                flush=True,
            )
    first = {k: float(np.mean(v[: cfg.log_every])) for k, v in history.items()}
    last = {k: float(np.mean(v[-cfg.log_every :])) for k, v in history.items()}
    return tower, predictor, {"slides": counts, "first": first, "last": last}


@torch.no_grad()
def drift(tower: SplitTower, windows: list[np.ndarray]) -> float:
    """Mean token cosine, student against frozen tower, on whole windows."""
    sims = []
    for s in range(0, len(windows), 32):
        x = tower.pixels(windows[s : s + 32])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=tower.mean.is_cuda):
            h = tower.shared(x)
            a, b = tower.tail(h, student=True).float(), tower.tail(h, student=False).float()
        sims.append(F.cosine_similarity(a, b, dim=-1).mean().item())
    return float(np.mean(sims))


def run_slide_jepa(cfg: SlideJepaConfig) -> dict:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    run = None
    if os.environ.get("RUNTRACK_URL"):
        from runtrack import Client

        config = json.loads(json.dumps(asdict(cfg), default=str))
        config["source"] = src = source()
        revision = src.get("sha", "") + ("-dirty" if src.get("dirty") else "")
        run = Client(os.environ["RUNTRACK_URL"]).start(
            PROJECT, cfg.output_dir.name, model=cfg.encoder, revision=revision, config=config
        )

    def log(step: int, metrics: dict[str, float]) -> None:
        if run is not None:
            run.log(step, metrics=metrics)

    try:
        tower, predictor, info = train(cfg, log)
        path = cfg.output_dir / f"student_seed{cfg.seed}.pt"
        torch.save(
            {
                "student": tower.student.state_dict(),
                "student_norm": tower.student_norm.state_dict(),
                "unfreeze": cfg.unfreeze,
                "predictor": predictor.state_dict(),
                "predictor_shape": {"width": cfg.width, "depth": cfg.depth, "heads": cfg.heads},
                "target": cfg.target,
            },
            path,
        )
        probe = Windows([], cfg)
        probe.slides = []
        if cfg.cric_dir:  # drift on CRIC slides held out of pretraining
            paths, _ = pretraining_slides(cfg)
            seen = {str(p) for p in paths}
            held = sorted({str(c.path) for c in e3.load_cric(cfg.cric_dir, 80.0)} - seen)[:40]
            probe.slides = [np.asarray(Image.open(p).convert("RGB")) for p in held]
        info["token_cosine_to_original"] = drift(tower, probe(256)) if probe.slides else None
        results = {"config": json.loads(json.dumps(asdict(cfg), default=str)), **info}
        (cfg.output_dir / "results.json").write_text(json.dumps(results, indent=1))
        print(json.dumps({k: v for k, v in info.items() if k != "slides"}), flush=True)
        if run is not None and info["token_cosine_to_original"] is not None:
            log(cfg.steps + 1, {"eval/token_cosine_to_original": info["token_cosine_to_original"]})
    except BaseException as error:
        if run is not None:
            status = "cancelled" if isinstance(error, KeyboardInterrupt) else "failed"
            run.finish(status, error="".join(traceback.format_exception(error)))
        raise
    if run is not None:
        run.finish()
    return results
