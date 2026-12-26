"""E1: train a predictor for the hidden cell in frozen MedSigLIP space (docs/e1-e3-plan.md).

The predictor sees only the full image (frozen encoder patch tokens) and the box of cell A, and
predicts the centred embedding of A alone, `c(only_A) = E(only_A) - E(empty)`. It is scored
exactly as S0 scores its queries: recall at 1 of A against all test samples of the same overlap
bin, with the S0 baselines (`full`, `ridge_full`, `ridge_pair`) refitted on the same, larger
training set. Test samples are drawn as in S0 (same split and seed), so they are the samples S0
scored.

The design follows CD-JEPA v8: `DialoguePredictor`'s box query token over patch tokens, and its
`0.5 * MSE + 0.5 * queue InfoNCE` predictor loss in standardized target units, with samples of
the same source cell masked out as negatives.
"""

import json
import multiprocessing as mp
import os
import time
import traceback
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoImageProcessor, AutoModel

from med_jepa import cells as isbi14
from med_jepa import cx22
from med_jepa.cells import Cell, Sample, make_sample, split_by_image
from med_jepa.probe import (
    BINS,
    ProbeConfig,
    bin_name,
    build_samples,
    choose_ridge,
    cosine,
    retrieval,
    ridge_predict,
)
from med_jepa.tracking import PROJECT, scalars, source

LOSSES = ("infonce", "cosine", "mse")


@dataclass
class E1Config:
    data_dir: Path
    output_dir: Path
    dataset: str = "cx22"
    encoder: str = "google/medsiglip-448"
    loss: str = "infonce"
    train_per_bin: int = 3000
    test_per_bin: int = 200
    val_fraction: float = 0.1  # of training cells, for choosing the epoch
    test_fraction: float = 0.4
    canvas: int = 384
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    epochs: int = 40
    batch_size: int = 256
    lr: float = 3e-4
    weight_decay: float = 0.05
    width: int = 512
    layers: int = 4
    heads: int = 8
    dropout: float = 0.1
    queue_size: int = 4096
    temperature: float = 0.07
    grid: int = 16  # patch tokens are average-pooled to grid x grid
    workers: int = 8
    device: str = "cuda"


class TokenEncoder:
    """A frozen SigLIP-family encoder returning, per image, its pooled image embedding (the vector
    S0 scores) and its patch tokens average-pooled to a grid x grid map."""

    def __init__(self, model_id: str, device: str, grid: int):
        processor = AutoImageProcessor.from_pretrained(model_id)
        size = processor.size
        self.side = int(size.get("height") or size.get("shortest_edge"))
        self.mean = torch.tensor(processor.image_mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(processor.image_std, device=device).view(1, 3, 1, 1)
        model = AutoModel.from_pretrained(model_id, dtype=torch.float32)
        self.vision = model.vision_model.to(device).eval()
        self.device = device
        self.grid = grid
        self.dim = int(model.config.vision_config.hidden_size)

    @torch.no_grad()
    def __call__(
        self, images: list[np.ndarray], tokens: bool, batch_size: int = 64
    ) -> tuple[np.ndarray, np.ndarray | None]:
        pooled, grids = [], []
        for start in range(0, len(images), batch_size):
            batch = torch.from_numpy(np.stack(images[start : start + batch_size]))
            x = batch.to(self.device).permute(0, 3, 1, 2).float() / 255.0
            x = F.interpolate(x, size=(self.side, self.side), mode="bilinear", antialias=True)
            x = (x - self.mean) / self.std
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
                out = self.vision(pixel_values=x)
            pooled.append(out.pooler_output.float().cpu().numpy())
            if tokens:
                h = out.last_hidden_state.float()
                side = int(round(h.shape[1] ** 0.5))
                h = h.transpose(1, 2).reshape(len(x), -1, side, side)
                h = F.adaptive_avg_pool2d(h, self.grid).flatten(2).transpose(1, 2)
                grids.append(h.half().cpu().numpy())
        return np.concatenate(pooled), (np.concatenate(grids) if tokens else None)


class HiddenCellPredictor(nn.Module):
    """CD-JEPA's `DialoguePredictor`: one query token from the box of cell A attends over the
    projected patch tokens through a transformer decoder; a head maps it to the target space."""

    def __init__(self, token_dim: int, target_dim: int, cfg: E1Config):
        super().__init__()
        d = cfg.width
        self.patch_proj = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, d))
        self.pos = nn.Parameter(torch.zeros(1, cfg.grid * cfg.grid, d))
        self.box_encoder = nn.Sequential(
            nn.Linear(8, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d)
        )
        layer = nn.TransformerDecoderLayer(
            d_model=d,
            nhead=cfg.heads,
            dim_feedforward=4 * d,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=cfg.layers)
        self.out_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, target_dim))

    @staticmethod
    def box_features(box: torch.Tensor) -> torch.Tensor:
        x1, y1, x2, y2 = box.unbind(-1)
        centre_x, centre_y = (x1 + x2) / 2, (y1 + y2) / 2
        return torch.stack([x1, y1, x2, y2, centre_x, centre_y, x2 - x1, y2 - y1], dim=-1)

    def forward(self, tokens: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
        memory = self.patch_proj(tokens.float()) + self.pos
        query = self.box_encoder(self.box_features(box)).unsqueeze(1)
        return self.out_head(self.decoder(tgt=query, memory=memory).squeeze(1))


class DuplicateAwareInfoNCEQueue(nn.Module):
    """Symmetric InfoNCE with a FIFO queue of past targets as extra negatives, where targets
    sharing a group id with the query (the same source cell) are masked out. A copy of CD-JEPA's
    `cd_jepa.page_model.DuplicateAwareInfoNCEQueue`, keeping med-jepa free of cd-jepa's deps."""

    def __init__(self, dim: int, queue_size: int = 4096, temperature: float = 0.07):
        super().__init__()
        self.queue_size = queue_size
        self.temperature = temperature
        self.queue_vecs: torch.Tensor
        self.queue_gids: torch.Tensor
        self.register_buffer("queue_vecs", torch.zeros(queue_size, dim))
        self.register_buffer("queue_gids", torch.full((queue_size,), -1, dtype=torch.long))
        self.ptr = 0
        self.filled = 0

    def forward(self, preds: torch.Tensor, targets: torch.Tensor, gids: torch.Tensor):
        p = F.normalize(preds.float(), dim=-1)
        t = F.normalize(targets.float(), dim=-1)
        n = len(p)
        eye = torch.eye(n, dtype=torch.bool, device=p.device)
        bank = torch.cat([t, self.queue_vecs[: self.filled]])
        bank_gids = torch.cat([gids, self.queue_gids[: self.filled]])
        sim = p @ bank.T
        dup = gids[:, None] == bank_gids[None, :]
        dup[:, :n] &= ~eye
        labels = torch.arange(n, device=p.device)
        logits_p2t = (sim / self.temperature).masked_fill(dup, float("-inf"))
        logits_t2p = (sim[:, :n].T / self.temperature).masked_fill(dup[:, :n], float("-inf"))
        loss = 0.5 * (F.cross_entropy(logits_p2t, labels) + F.cross_entropy(logits_t2p, labels))
        self.enqueue(t.detach(), gids)
        return loss

    @torch.no_grad()
    def enqueue(self, vecs: torch.Tensor, gids: torch.Tensor) -> None:
        for v, g in zip(vecs, gids, strict=True):
            self.queue_vecs[self.ptr] = v
            self.queue_gids[self.ptr] = g
            self.ptr = (self.ptr + 1) % self.queue_size
            self.filled = min(self.filled + 1, self.queue_size)


def predictor_loss(
    loss: str, queue: DuplicateAwareInfoNCEQueue | None, pred, target, gids
) -> torch.Tensor:
    if loss == "cosine":
        return (1 - F.cosine_similarity(pred, target, dim=-1)).mean()
    mse = F.mse_loss(pred, target)
    if loss == "mse":
        return mse
    assert queue is not None
    return 0.5 * mse + 0.5 * queue(pred, target, gids)


# Training samples are drawn in worker processes; these globals are set before the fork.
_CELLS: list[Cell] = []
_POOL: np.ndarray = np.zeros((1, 3), np.uint8)
_CANVAS = 384


def _draw(task: tuple[int, int, int, int]) -> list[tuple[int, int, Sample]]:
    bin_idx, chunk, count, seed = task
    rng = np.random.default_rng([seed, bin_idx, chunk])
    out: list[tuple[int, int, Sample]] = []
    while len(out) < count:
        a, b = rng.choice(len(_CELLS), size=2, replace=False)
        sample = make_sample(_CELLS[a], _CELLS[b], BINS[bin_idx], _POOL, _CANVAS, rng)
        if sample is not None:
            out.append((bin_idx, int(a), sample))
    return out


VIEWS = ("full", "without_a", "only_a", "empty")


def encode_stream(encoder: TokenEncoder, batches, total: int) -> dict[str, np.ndarray]:
    """Encode samples as they arrive, keeping embeddings and never the images."""
    store: dict[str, Any] = {v: [] for v in VIEWS}
    store.update(tokens=[], box=[], bin=[], cell=[])
    done, t0 = 0, time.time()
    for chunk in batches:
        samples = [s for _, _, s in chunk]
        for view in VIEWS:
            pooled, grid = encoder([getattr(s, view) for s in samples], tokens=view == "full")
            store[view].append(pooled)
            if grid is not None:
                store["tokens"].append(grid)
        store["box"].append(np.array([s.box_a for s in samples], np.float32))
        store["bin"].append(np.array([b for b, _, _ in chunk]))
        store["cell"].append(np.array([c for _, c, _ in chunk]))
        done += len(chunk)
        if done % 2000 < len(chunk):
            print(
                f"  encoded {done}/{total} samples, {done / (time.time() - t0):.0f}/s", flush=True
            )
    return {k: np.concatenate(v) for k, v in store.items()}


def encode_train(encoder, cells: list[Cell], pool, cfg: E1Config, seed: int):
    global _CELLS, _POOL, _CANVAS
    _CELLS, _POOL, _CANVAS = cells, pool, cfg.canvas
    chunk = 32
    tasks = [
        (b, i, min(chunk, cfg.train_per_bin - i * chunk), 1000 + seed)
        for b in range(len(BINS))
        for i in range((cfg.train_per_bin + chunk - 1) // chunk)
    ]
    with mp.get_context("fork").Pool(cfg.workers) as workers:
        return encode_stream(encoder, workers.imap(_draw, tasks), cfg.train_per_bin * len(BINS))


def encode_test(encoder, cells: list[Cell], pool, cfg: E1Config, seed: int):
    """The S0 test samples: same cells, per-bin count and seed as `run_probe` draws."""
    probe_cfg = ProbeConfig(cfg.data_dir, cfg.output_dir, canvas=cfg.canvas)
    samples = build_samples(cells, pool, cfg.test_per_bin, probe_cfg, 2 * seed + 1)
    names = [bin_name(b) for b in BINS]
    index = {c.source: i for i, c in enumerate(cells)}
    chunk = [(names.index(b), index[s.cell_a], s) for b, s in samples]
    return encode_stream(encoder, [chunk], len(chunk))


def cached(cfg: E1Config, part: str, make) -> dict[str, np.ndarray]:
    """Encodings depend only on the data, encoder and sample settings, not on the loss, so runs
    that differ only in training share them through `<output_dir>/../e1_cache/`."""
    key = (
        f"{cfg.dataset}_{cfg.encoder.split('/')[-1]}_c{cfg.canvas}_g{cfg.grid}"
        f"_tr{cfg.train_per_bin}_te{cfg.test_per_bin}_tf{cfg.test_fraction}_{part}"
    )
    path = cfg.output_dir.parent / "e1_cache" / f"{key}.npz"
    if path.exists():
        print(f"  using cached encodings {path.name}", flush=True)
        with np.load(path) as data:
            return {k: data[k] for k in data.files}
    data = make()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.npz")
    np.savez(tmp, **data)
    os.replace(tmp, path)
    return data


def scores(query: np.ndarray, target: np.ndarray, data: dict) -> dict:
    """S0 scoring: recall within each overlap bin and over all samples."""
    out = {}
    cells = [str(c) for c in data["cell"]]
    for b, name in enumerate([bin_name(x) for x in BINS] + ["all"]):
        keep = np.ones(len(query), bool) if name == "all" else data["bin"] == b
        kept = [c for c, k in zip(cells, keep, strict=True) if k]
        out[name] = {
            "cosine": float(cosine(query[keep], target[keep]).mean()),
            **retrieval(query[keep], target[keep], kept),
        }
    return out


def train_seed(cfg: E1Config, train: dict, test: dict, seed: int, log) -> dict:
    device = cfg.device
    torch.manual_seed(seed)
    target = train["only_a"] - train["empty"]
    mean, std = target.mean(0), target.std(0) + 1e-6
    y = torch.from_numpy((target - mean) / std).float().to(device)
    tokens = torch.from_numpy(train["tokens"]).to(device)
    boxes = torch.from_numpy(train["box"]).to(device)
    gids = torch.from_numpy(train["cell"]).long().to(device)

    # choose the epoch on samples whose cell A is in a held-out tenth of the training cells
    rng = np.random.default_rng(seed)
    ids = np.unique(train["cell"])
    held = set(rng.choice(ids, size=max(1, int(len(ids) * cfg.val_fraction)), replace=False))
    val = np.array([c in held for c in train["cell"]])
    fit_idx = torch.from_numpy(np.nonzero(~val)[0]).to(device)
    val_idx = torch.from_numpy(np.nonzero(val)[0]).to(device)

    model = HiddenCellPredictor(tokens.shape[-1], y.shape[1], cfg).to(device)
    queue = (
        DuplicateAwareInfoNCEQueue(y.shape[1], cfg.queue_size, cfg.temperature).to(device)
        if cfg.loss == "infonce"
        else None
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    batch_size = min(cfg.batch_size, len(fit_idx))
    steps = cfg.epochs * (len(fit_idx) // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.lr, total_steps=steps, pct_start=0.05)

    def predict(t: torch.Tensor, b: torch.Tensor) -> np.ndarray:
        model.eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(t), 512):
                out.append(model(t[s : s + 512], b[s : s + 512]).float().cpu().numpy())
        model.train()
        return np.concatenate(out) * std  # standardized prediction to c(only_A) - mu

    best: dict[str, Any] = {"val_r1": -1.0}
    val_target = target[val] - mean
    val_cells = [str(c) for c in train["cell"][val]]
    for epoch in range(1, cfg.epochs + 1):
        perm = fit_idx[torch.randperm(len(fit_idx), device=device)]
        losses = []
        for s in range(0, len(perm) - batch_size + 1, batch_size):
            i = perm[s : s + batch_size]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                pred = model(tokens[i], boxes[i])
            loss = predictor_loss(cfg.loss, queue, pred.float(), y[i], gids[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(float(loss.detach()))
        vq = predict(tokens[val_idx], boxes[val_idx])
        val_r1 = retrieval(vq, val_target, val_cells)["r1"]
        val_cos = float(cosine(vq, val_target).mean())
        log(
            epoch,
            {
                f"seed{seed}/train_loss": float(np.mean(losses)),
                f"seed{seed}/val_r1": val_r1,
                f"seed{seed}/val_cosine": val_cos,
            },
        )
        print(
            f"seed {seed} epoch {epoch}: loss {np.mean(losses):.4f} val r1 {val_r1:.3f}", flush=True
        )
        if val_r1 > best["val_r1"]:
            best = {
                "val_r1": val_r1,
                "epoch": epoch,
                "state": {k: v.detach().clone() for k, v in model.state_dict().items()},
            }
    model.load_state_dict(best["state"])
    torch.save(best["state"], cfg.output_dir / f"predictor_seed{seed}.pt")

    # baselines refitted on the same training samples, as S0 fits them
    train_ids = [str(c) for c in train["cell"]]
    c_train = {v: train[v] - train["empty"] for v in ("full", "without_a")}
    c_test = {v: test[v] - test["empty"] for v in ("full", "without_a", "only_a")}
    ridge_full, lam_full, _ = choose_ridge(c_train["full"], target, train_ids, seed)
    pair = np.concatenate([c_train["full"], c_train["without_a"]], axis=1)
    ridge_pair, lam_pair, _ = choose_ridge(pair, target, train_ids, seed)
    test_pair = np.concatenate([c_test["full"], c_test["without_a"]], axis=1)
    test_tokens = torch.from_numpy(test["tokens"]).to(device)
    test_boxes = torch.from_numpy(test["box"]).to(device)
    goal = c_test["only_a"] - mean
    queries = {
        "predictor": predict(test_tokens, test_boxes),
        "full": c_test["full"] - mean,
        "ridge_full": ridge_predict(ridge_full, c_test["full"]) - mean,
        "ridge_pair": ridge_predict(ridge_pair, test_pair) - mean,
    }
    result = {q: scores(v, goal, test) for q, v in queries.items()}
    result["best_epoch"] = best["epoch"]
    result["val_r1"] = best["val_r1"]
    result["ridge_lambda"] = {"full": lam_full, "pair": lam_pair}
    return result


def summarize(per_seed: list[dict]) -> dict:
    def walk(records: list[Any]) -> Any:
        if isinstance(records[0], dict):
            return {k: walk([r[k] for r in records]) for k in records[0]}
        values = np.array(records, dtype=float)
        return {"mean": float(values.mean()), "sd": float(values.std())}

    return walk(
        [{q: r[q] for q in ("predictor", "full", "ridge_full", "ridge_pair")} for r in per_seed]
    )


def run_e1(cfg: E1Config) -> dict:
    assert cfg.loss in LOSSES, cfg.loss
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
            names = sorted(metrics)
            for s in range(0, len(names), 128):
                run.log(step, metrics={n: metrics[n] for n in names[s : s + 128]})

    try:
        if cfg.dataset == "cx22":
            cells, pool = cx22.load_pool(cfg.data_dir)
        else:
            cells, pool = isbi14.load_pool(cfg.data_dir)
        encoder = TokenEncoder(cfg.encoder, cfg.device, cfg.grid)
        per_seed = []
        for seed in cfg.seeds:
            train_cells, test_cells = split_by_image(cells, cfg.test_fraction, seed)
            print(f"seed {seed}: {len(train_cells)} train cells, {len(test_cells)} test cells")
            train = cached(
                cfg, f"train_s{seed}", partial(encode_train, encoder, train_cells, pool, cfg, seed)
            )
            test = cached(
                cfg, f"test_s{seed}", partial(encode_test, encoder, test_cells, pool, cfg, seed)
            )
            per_seed.append(train_seed(cfg, train, test, seed, log))
            print(json.dumps({q: per_seed[-1][q]["all"] for q in ("predictor", "ridge_full")}))
        results = {
            "config": json.loads(json.dumps(asdict(cfg), default=str)),
            "summary": summarize(per_seed),
            "per_seed": {str(s): r for s, r in zip(cfg.seeds, per_seed, strict=True)},
        }
        (cfg.output_dir / "results.json").write_text(json.dumps(results, indent=1))
        log(cfg.epochs + 1, scalars(results["summary"]))
    except BaseException as error:
        if run is not None:
            status = "cancelled" if isinstance(error, KeyboardInterrupt) else "failed"
            run.finish(status, error="".join(traceback.format_exception(error)))
        raise
    if run is not None:
        run.finish()
    return results
