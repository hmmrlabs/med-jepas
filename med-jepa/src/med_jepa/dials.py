"""E6: the indicator-light toy, measured (docs/e1-e3-plan.md).

A 64 x 64 panel shows two dials, A (left) and B (right), each pointing at one of 8 positions, and
an indicator light below them: green when B = A, red when B = A + 1 (mod 8). Every (A, light)
pair is equally likely. This is the toy of "Latent SSL doesn't touch grass" (jchencxh.github.io,
2026-12-13), which argues without measurements that a two-view LeJEPA with flip and tint views
can match its targets from the dials alone and so has no reason to encode the light.

The downstream task is the post's: with dial B covered, predict B from the frozen encoder. An
encoder that reads both dials but not the light can only narrow B to {A, A + 1}, so a linear
probe tops out near 0.5; one that also reads the light can reach 1.0.

Arms, all with the same tiny ViT, steps, batch and optimiser:

    lejepa       two views (tint; flip and tint), LeJEPA loss: view-matching MSE to the views'
                 mean plus SIGReg (Epps-Pulley over random slices), as in the post
    lejepa_mask  the same, and each view also loses 1 to 3 random rectangles (a commenter's
                 untested fix: if one view hides dial B, matching the other needs the light)
    ijepa        I-JEPA: context blocks to predicted target-block tokens of an EMA encoder
    mae          masked autoencoder, 75% of patches hidden, pixels of hidden patches predicted
    supervised   cross-entropy on A, B and the light, with dial B covered half the time (ceiling)
    random       the untrained encoder (floor)

Probes, on the encoder's tokens average-pooled to a 2 x 2 grid: the E3 class-balanced linear probe
and a one-hidden-layer MLP, for A, B and the light, on full panels and on panels with dial B
covered. Two light conditions: 8 px at full colour, and 3 px at 15% contrast to the background.
"""

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from med_jepa import e3

SIDE = 64
PATCH = 8
GRID = SIDE // PATCH
RADIUS = 11.0
DIAL_A = (28.0, 16.0)  # y, x
DIAL_B = (28.0, 48.0)
LIGHT = (52.0, 32.0)
ARMS = ("lejepa", "lejepa_mask", "ijepa", "mae", "supervised", "random")


@dataclass
class DialsConfig:
    output_dir: Path
    arms: list[str] = field(default_factory=lambda: list(ARMS))
    # light conditions as (side in px, contrast): 1.0 is full red or green, 0.15 is a faint tint
    # of the grey background
    lights: list[tuple[int, float]] = field(default_factory=lambda: [(8, 1.0), (3, 0.15)])
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    steps: int = 4000
    batch_size: int = 256
    lr: float = 5e-4
    weight_decay: float = 0.05
    warmup: int = 500
    dim: int = 192
    depth: int = 6
    heads: int = 3
    proj_dim: int = 128
    sigreg_weight: float = 0.05  # LeJEPA's lambda: (1 - lambda) * matching + lambda * SIGReg
    sigreg_slices: int = 256
    tint: float = 0.1
    jitter: int = 3
    noise: float = 0.03
    probe_train: int = 20000
    probe_val: int = 5000
    probe_test: int = 5000
    log_every: int = 500
    device: str = "cuda"


# ---------------------------------------------------------------- panels


def labels(rng: torch.Generator, n: int, device: str) -> dict[str, torch.Tensor]:
    a = torch.randint(0, 8, (n,), generator=rng, device=device)
    light = torch.randint(0, 2, (n,), generator=rng, device=device)  # 0 green, 1 red
    return {"a": a, "light": light, "b": (a + light) % 8}


def render(
    lab: dict[str, torch.Tensor],
    rng: torch.Generator,
    light_size: int,
    cover_b: torch.Tensor | None = None,
    jitter: int = 3,
    noise: float = 0.03,
    contrast: float = 1.0,
) -> torch.Tensor:
    """Panels as (n, 3, 64, 64) floats in [0, 1]. `cover_b` (bool per panel) paints a grey disc
    over dial B."""
    a, b, light = lab["a"], lab["b"], lab["light"]
    n, device = len(a), a.device
    ys = torch.arange(SIDE, device=device, dtype=torch.float32).view(1, SIDE, 1)
    xs = torch.arange(SIDE, device=device, dtype=torch.float32).view(1, 1, SIDE)
    shift = torch.randint(-jitter, jitter + 1, (n, 2), generator=rng, device=device).float()
    sy, sx = shift[:, 0].view(n, 1, 1), shift[:, 1].view(n, 1, 1)
    img = torch.full((n, 3, SIDE, SIDE), 0.45, device=device)
    for (cy, cx), k in ((DIAL_A, a), (DIAL_B, b)):
        dy, dx = ys - (cy + sy), xs - (cx + sx)
        r = torch.sqrt(dy.square() + dx.square())
        theta = (k.float() * math.pi / 4).view(n, 1, 1)  # 0 points up, clockwise
        along = dx * torch.sin(theta) - dy * torch.cos(theta)
        across = (dx * torch.cos(theta) + dy * torch.sin(theta)).abs()
        face = r <= RADIUS
        ring = (r - RADIUS).abs() <= 1.0
        needle = (along >= 0) & (along <= RADIUS - 2) & (across <= 1.1)
        img = torch.where(face.unsqueeze(1), torch.tensor(0.2, device=device), img)
        img = torch.where((ring | needle).unsqueeze(1), torch.tensor(0.95, device=device), img)
    ly, lx = ys - (LIGHT[0] + sy), xs - (LIGHT[1] + sx)
    half = light_size / 2
    spot = ((ly.abs() < half) & (lx.abs() < half)).unsqueeze(1)
    green = torch.tensor([0.1, 0.8, 0.15], device=device).view(1, 3, 1, 1)
    red = torch.tensor([0.85, 0.12, 0.1], device=device).view(1, 3, 1, 1)
    colour = torch.where(light.view(n, 1, 1, 1).bool(), red, green)
    colour = 0.45 + contrast * (colour - 0.45)
    img = torch.where(spot, colour.expand(n, 3, SIDE, SIDE), img)
    if cover_b is not None:
        dy, dx = ys - (DIAL_B[0] + sy), xs - (DIAL_B[1] + sx)
        disc = (torch.sqrt(dy.square() + dx.square()) <= RADIUS + 2).unsqueeze(1)
        img = torch.where(disc & cover_b.view(n, 1, 1, 1), torch.tensor(0.45, device=device), img)
    img = img + noise * torch.randn(img.shape, generator=rng, device=device)
    return img.clamp(0, 1)


def tint(x: torch.Tensor, rng: torch.Generator, amount: float) -> torch.Tensor:
    gain = 1 + amount * (2 * torch.rand(len(x), 3, 1, 1, generator=rng, device=x.device) - 1)
    return (x * gain).clamp(0, 1)


def erase(x: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
    """1 to 3 grey rectangles per panel, each 12 to 28 px a side."""
    n, device = len(x), x.device
    ys = torch.arange(SIDE, device=device).view(1, SIDE, 1)
    xs = torch.arange(SIDE, device=device).view(1, 1, SIDE)
    keep = torch.ones(n, SIDE, SIDE, dtype=torch.bool, device=device)
    count = torch.randint(1, 4, (n,), generator=rng, device=device)
    for i in range(3):
        h = torch.randint(12, 29, (n, 1, 1), generator=rng, device=device)
        w = torch.randint(12, 29, (n, 1, 1), generator=rng, device=device)
        top = (torch.rand(n, 1, 1, generator=rng, device=device) * (SIDE - h)).long()
        left = (torch.rand(n, 1, 1, generator=rng, device=device) * (SIDE - w)).long()
        rect = (ys >= top) & (ys < top + h) & (xs >= left) & (xs < left + w)
        keep &= ~(rect & (count > i).view(n, 1, 1))
    return torch.where(keep.unsqueeze(1), x, torch.tensor(0.45, device=device))


# ---------------------------------------------------------------- model


class ViT(nn.Module):
    """A tiny ViT: 8 px patches on 64 px panels (8 x 8 tokens), learned positions, no class
    token. `keep` (n, k) indices run the encoder on a subset of tokens."""

    def __init__(self, dim: int, depth: int, heads: int):
        super().__init__()
        self.embed = nn.Conv2d(3, dim, PATCH, PATCH)
        self.pos = nn.Parameter(torch.randn(1, GRID * GRID, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            dim, heads, 4 * dim, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
        )
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, keep: torch.Tensor | None = None) -> torch.Tensor:
        t = self.embed(x * 2 - 1).flatten(2).transpose(1, 2) + self.pos
        if keep is not None:
            t = gather(t, keep)
        return self.norm(self.blocks(t))


def gather(t: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    return torch.gather(t, 1, idx.unsqueeze(-1).expand(-1, -1, t.shape[-1]))


class Predictor(nn.Module):
    """Narrow transformer over context tokens plus mask tokens at target positions."""

    def __init__(self, dim: int, width: int, depth: int, heads: int, out: int):
        super().__init__()
        self.inp = nn.Linear(dim, width)
        self.mask = nn.Parameter(torch.zeros(1, 1, width))
        self.pos = nn.Parameter(torch.randn(1, GRID * GRID, width) * 0.02)
        layer = nn.TransformerEncoderLayer(
            width,
            heads,
            4 * width,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, out))

    def forward(self, ctx: torch.Tensor, ctx_idx: torch.Tensor, tgt_idx: torch.Tensor):
        pos = self.pos.expand(len(ctx), -1, -1)
        c = self.inp(ctx) + gather(pos, ctx_idx)
        m = self.mask.expand(len(ctx), tgt_idx.shape[1], -1) + gather(pos, tgt_idx)
        h = self.blocks(torch.cat([c, m], 1))
        return self.out(h[:, c.shape[1] :])


def sigreg(z: torch.Tensor, slices: int, gen: torch.Generator) -> torch.Tensor:
    """SIGReg (LeJEPA, Balestriero and LeCun 2025): the Epps-Pulley statistic between each random
    1-D projection of the batch and N(0, 1), weighted by the Gaussian window and integrated by the
    trapezoid rule on [-5, 5] with 17 knots, averaged over slices."""
    z = z.float()
    a = torch.randn(z.shape[1], slices, generator=gen, device=z.device)
    a = a / a.norm(dim=0, keepdim=True)
    t = torch.linspace(-5, 5, 17, device=z.device)
    window = torch.exp(-0.5 * t.square())
    x = (z @ a).unsqueeze(-1) * t  # n, slices, knots
    re, im = torch.cos(x).mean(0), torch.sin(x).mean(0)
    err = ((re - window).square() + im.square()) * window
    return (torch.trapezoid(err, t, dim=-1) * len(z)).mean()


def blocks_mask(rng: np.random.Generator, n: int, count: int, scale: tuple):
    """For each of n panels, `count` rectangles on the 8 x 8 grid; returns target index lists
    (equal length per batch, padded by repeats) and context index lists (the rest)."""
    tgts, ctxs = [], []
    for _ in range(n):
        m = np.zeros((GRID, GRID), bool)
        for _ in range(count):
            area = rng.uniform(*scale) * GRID * GRID
            ratio = math.exp(rng.uniform(math.log(0.75), math.log(1.5)))
            h = int(np.clip(round(math.sqrt(area * ratio)), 1, GRID))
            w = int(np.clip(round(math.sqrt(area / ratio)), 1, GRID))
            top, left = rng.integers(0, GRID - h + 1), rng.integers(0, GRID - w + 1)
            m[top : top + h, left : left + w] = True
        tgts.append(np.flatnonzero(m.ravel()))
        ctxs.append(np.flatnonzero(~m.ravel()))
    nt = min(len(t) for t in tgts)
    nc = min(len(c) for c in ctxs)
    tgt = np.stack([rng.choice(t, nt, replace=False) for t in tgts])
    ctx = np.stack([rng.choice(c, nc, replace=False) for c in ctxs])
    return tgt, ctx


def patches(x: torch.Tensor) -> torch.Tensor:
    """(n, 3, 64, 64) to (n, 64, 192), each patch's pixels normalised as in MAE."""
    p = x.unfold(2, PATCH, PATCH).unfold(3, PATCH, PATCH)  # n, 3, 8, 8, 8, 8
    p = p.permute(0, 2, 3, 1, 4, 5).reshape(len(x), GRID * GRID, -1)
    return (p - p.mean(-1, keepdim=True)) / (p.std(-1, keepdim=True) + 1e-6)


# ---------------------------------------------------------------- training


def train_arm(arm: str, light: tuple[int, float], seed: int, cfg: DialsConfig, log) -> ViT:
    light_size, contrast = light
    torch.manual_seed(seed)
    device = cfg.device
    gen = torch.Generator(device=device).manual_seed(seed)
    nprng = np.random.default_rng(seed)
    enc = ViT(cfg.dim, cfg.depth, cfg.heads).to(device)
    if arm == "random":
        return enc.eval()
    extra: nn.ModuleDict = nn.ModuleDict()
    if arm.startswith("lejepa"):
        extra["proj"] = nn.Sequential(
            nn.Linear(cfg.dim, 512), nn.BatchNorm1d(512), nn.GELU(), nn.Linear(512, cfg.proj_dim)
        )
    elif arm == "ijepa":
        extra["pred"] = Predictor(cfg.dim, 96, 4, 3, cfg.dim)
        target = ViT(cfg.dim, cfg.depth, cfg.heads).to(device)
        target.load_state_dict(enc.state_dict())
        target.requires_grad_(False)
    elif arm == "mae":
        extra["dec"] = Predictor(cfg.dim, 128, 2, 4, 3 * PATCH * PATCH)
    elif arm == "supervised":
        extra["heads"] = nn.Linear(4 * cfg.dim, 8 + 8 + 2)
    extra = extra.to(device)
    params = list(enc.parameters()) + list(extra.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    def lr_at(step: int) -> float:
        if step < cfg.warmup:
            return cfg.lr * (step + 1) / cfg.warmup
        p = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
        return cfg.lr * 0.5 * (1 + math.cos(math.pi * p))

    start = time.time()
    for step in range(cfg.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        lab = labels(gen, cfg.batch_size, device)
        cover = None
        if arm == "supervised":
            cover = torch.rand(cfg.batch_size, generator=gen, device=device) < 0.5
        x = render(lab, gen, light_size, cover, cfg.jitter, cfg.noise, contrast)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            if arm.startswith("lejepa"):
                v1 = tint(x, gen, cfg.tint)
                v2 = tint(torch.flip(x, dims=[3]), gen, cfg.tint)
                if arm == "lejepa_mask":
                    v1, v2 = erase(v1, gen), erase(v2, gen)
                z = extra["proj"](enc(torch.cat([v1, v2])).mean(1)).float()
                z1, z2 = z.chunk(2)
                centre = (z1 + z2) / 2
                match = ((z1 - centre).square().sum(1) + (z2 - centre).square().sum(1)).mean() / 2
                reg = (sigreg(z1, cfg.sigreg_slices, gen) + sigreg(z2, cfg.sigreg_slices, gen)) / 2
                loss = (1 - cfg.sigreg_weight) * match + cfg.sigreg_weight * reg
                parts = {"match": match.item(), "sigreg": reg.item()}
            elif arm == "ijepa":
                tgt, ctx = blocks_mask(nprng, cfg.batch_size, 4, (0.1, 0.2))
                tgt_t = torch.from_numpy(tgt).to(device)
                ctx_t = torch.from_numpy(ctx).to(device)
                with torch.no_grad():
                    full = F.layer_norm(target(x).float(), (cfg.dim,))
                    want = gather(full, tgt_t)
                got = extra["pred"](enc(x, ctx_t), ctx_t, tgt_t).float()
                loss = F.smooth_l1_loss(got, want)
                parts = {"jepa": loss.item()}
            elif arm == "mae":
                order = torch.argsort(
                    torch.rand(cfg.batch_size, GRID * GRID, generator=gen, device=device), 1
                )
                keep, hide = order[:, :16], order[:, 16:]
                got = extra["dec"](enc(x, keep), keep, hide).float()
                loss = F.mse_loss(got, gather(patches(x), hide))
                parts = {"mae": loss.item()}
            else:  # supervised
                h = enc(x).transpose(1, 2).reshape(len(x), cfg.dim, GRID, GRID)
                h = F.adaptive_avg_pool2d(h, 2).flatten(1)
                out = extra["heads"](h).float()
                loss = (
                    F.cross_entropy(out[:, :8], lab["a"])
                    + F.cross_entropy(out[:, 8:16], lab["b"])
                    + F.cross_entropy(out[:, 16:], lab["light"])
                )
                parts = {"ce": loss.item()}
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if arm == "ijepa":
            m = 0.996 + (1 - 0.996) * step / cfg.steps
            with torch.no_grad():
                for pt, pe in zip(target.parameters(), enc.parameters(), strict=True):
                    pt.mul_(m).add_(pe.detach(), alpha=1 - m)
        if step % cfg.log_every == 0 or step == cfg.steps - 1:
            log(
                {
                    "arm": arm,
                    "light": f"{light_size}:{contrast}",
                    "seed": seed,
                    "step": step,
                    "loss": round(float(loss), 4),
                    **{k: round(v, 4) for k, v in parts.items()},
                    "sec": round(time.time() - start, 1),
                }
            )
    return enc.eval()


@torch.no_grad()
def embed(enc: ViT, x: torch.Tensor, dim: int) -> dict[str, np.ndarray]:
    grids, means = [], []
    for s in range(0, len(x), 1024):
        h = enc(x[s : s + 1024]).float()
        g = h.transpose(1, 2).reshape(len(h), dim, GRID, GRID)
        grids.append(F.adaptive_avg_pool2d(g, 2).flatten(1).cpu().numpy())
        means.append(h.mean(1).cpu().numpy())
    return {"grid2": np.concatenate(grids), "mean": np.concatenate(means)}


def probe_sets(light: tuple[int, float], cfg: DialsConfig) -> dict:
    light_size, contrast = light
    """Fixed probe panels (one generator seed for every arm): full and with dial B covered."""
    gen = torch.Generator(device=cfg.device).manual_seed(12345)
    n = cfg.probe_train + cfg.probe_val + cfg.probe_test
    lab = labels(gen, n, cfg.device)
    sides = np.r_[
        np.zeros(cfg.probe_train, int),
        np.ones(cfg.probe_val, int),
        2 * np.ones(cfg.probe_test, int),
    ]
    full = render(lab, gen, light_size, None, cfg.jitter, cfg.noise, contrast)
    covered = render(
        lab,
        gen,
        light_size,
        torch.ones(n, dtype=torch.bool, device=cfg.device),
        cfg.jitter,
        cfg.noise,
        contrast,
    )
    return {
        "labels": {k: v.cpu().numpy() for k, v in lab.items()},
        "sides": sides,
        "full": full,
        "covered": covered,
    }


def mlp_probe(x: np.ndarray, y: np.ndarray, sides: np.ndarray, classes: int, device: str) -> float:
    """One hidden layer of 256 (GELU) on standardized inputs, full-batch AdamW for 1500 steps,
    weight decay chosen on validation; test balanced accuracy. B = A + light (mod 8) is an AND
    of A and the light, which a linear probe cannot compute from features that hold them apart."""
    mean, std = x[sides == 0].mean(0), x[sides == 0].std(0) + 1e-6
    xt = torch.from_numpy((x - mean) / std).float().to(device)
    yt = torch.from_numpy(y).long().to(device)
    tr = torch.from_numpy(sides == 0).to(device)
    best = None
    for decay in (1e-4, 1e-2, 1e-1):
        torch.manual_seed(0)
        net = nn.Sequential(nn.Linear(x.shape[1], 256), nn.GELU(), nn.Linear(256, classes))
        net = net.to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=decay)
        for _ in range(1500):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(net(xt[tr]), yt[tr]).backward()
            opt.step()
        with torch.no_grad():
            pred = net(xt).argmax(1).cpu().numpy()
        val = e3.metrics(y[sides == 1], pred[sides == 1], classes)["balanced_acc"]
        test = e3.metrics(y[sides == 2], pred[sides == 2], classes)["balanced_acc"]
        if best is None or val > best[0]:
            best = (val, test)
    assert best is not None
    return best[1]


def evaluate(enc: ViT, sets: dict, cfg: DialsConfig) -> dict:
    """Test balanced accuracy, keyed <view>/<task>/<probe>, on the 2 x 2 token grid."""
    out: dict = {}
    for view in ("full", "covered"):
        x = embed(enc, sets[view], cfg.dim)["grid2"]
        for task, classes in (("a", 8), ("b", 8), ("light", 2)):
            y = sets["labels"][task]
            row = e3.probe({"grid2": x}, y, sets["sides"], classes, {}, cfg.device)["grid2"]
            out[f"{view}/{task}/linear"] = row["balanced_acc"]
            out[f"{view}/{task}/mlp"] = mlp_probe(x, y, sets["sides"], classes, cfg.device)
    return out


def run_dials(cfg: DialsConfig) -> dict:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = cfg.output_dir / "train_log.jsonl"
    path = cfg.output_dir / "results.json"
    results: dict = json.loads(path.read_text()) if path.exists() else {}
    results["config"] = json.loads(json.dumps(asdict(cfg), default=str))

    def log(row: dict) -> None:
        print(json.dumps(row), flush=True)
        with log_path.open("a") as f:
            f.write(json.dumps(row) + "\n")

    for light in cfg.lights:
        sets = probe_sets(light, cfg)
        for arm in cfg.arms:
            for seed in cfg.seeds:
                key = f"light{light[0]}c{light[1]}/{arm}/{seed}"
                if key in results:
                    continue
                enc = train_arm(arm, light, seed, cfg, log)
                results[key] = evaluate(enc, sets, cfg)
                log({"result": key, **{k: round(v, 3) for k, v in results[key].items()}})
                path.write_text(json.dumps(results, indent=1))
                del enc
                torch.cuda.empty_cache()
    summary = summarize(results)
    (cfg.output_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    for k, (m, s) in sorted(summary.items()):
        if "/covered/b/" in k or "/light/" in k:
            print(f"{k}: {m:.3f} +- {s:.3f}")
    return results


def summarize(results: dict) -> dict:
    """Mean and sd over seeds, keyed light<size>c<contrast>/<arm>/<view>/<task>/<probe>."""
    groups: dict = {}
    for key, row in results.items():
        if key == "config":
            continue
        light, arm, _seed = key.split("/")
        for metric, v in row.items():
            groups.setdefault(f"{light}/{arm}/{metric}", []).append(v)
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in groups.items()}
