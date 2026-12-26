"""E1c: fine-tune MedSigLIP's last blocks with the hidden-cell objective, then swap them into
MedGemma 1.5 (docs/e1-e3-plan.md).

MedGemma 1.5's vision tower is MedSigLIP, so a MedSigLIP whose tokens carry more about hidden
cells can replace MedGemma's tower with no change to the language model. The risk is drift: if
the tokens move, MedGemma misreads them. So, as in CD-JEPA v8's joint run (last 4 ViT blocks
unfrozen, guardrail on), the student is the frozen trunk plus a trainable copy of the last K
blocks, and a guardrail keeps the student's tokens close to the frozen tower's tokens on both the
full composite and the clean single cell.

Loss per batch, with y the frozen tower's standardized `c(only_A)`:

    L = 0.5 * MSE(P(T_s(full), box), y) + 0.5 * InfoNCE_queue(...) + w * guard
    guard = mean over tokens of (1 - cos(T_s(x), T_t(x))) for x in {full, only_A}

Composites are drawn fresh every step, since the student's tokens change as it trains. The run
ends with (1) S0-style retrieval on the S0 test samples, (2) token drift on test images, and
(3) a MedGemma readout: the same prompt on the full composite through the original tower and
through the swapped tower, each compared with the original tower's answer on the true cell.
"""

import collections
import copy
import itertools
import json
import multiprocessing as mp
import os
import re
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from transformers import AutoImageProcessor, AutoModel

from med_jepa import cells as isbi14
from med_jepa import cx22, e1
from med_jepa.cells import Cell, Sample, split_by_image
from med_jepa.e1 import DuplicateAwareInfoNCEQueue, E1Config, HiddenCellPredictor, scores
from med_jepa.probe import BINS, ProbeConfig, bin_name, build_samples
from med_jepa.tracking import PROJECT, scalars, source

PROMPT = (
    "Describe the cell at the centre of this Pap smear image in one or two sentences "
    "(cytoplasm and nucleus), then name the most likely cell type."
)


@dataclass
class E1cConfig:
    data_dir: Path
    output_dir: Path
    dataset: str = "cx22"
    encoder: str = "google/medsiglip-448"
    llm: str = "google/medgemma-1.5-4b-it"
    unfreeze: int = 4  # last ViT blocks trained, as in CD-JEPA v8
    guard_weight: float = 1.0
    steps: int = 3000
    batch_size: int = 32
    lr_tower: float = 1e-5
    lr_predictor: float = 3e-4
    test_per_bin: int = 200
    test_fraction: float = 0.4
    canvas: int = 384
    seed: int = 0
    grid: int = 16
    readout_per_bin: int = 30  # MedGemma readout samples from each of the two heaviest bins
    workers: int = 8
    log_every: int = 50
    device: str = "cuda"
    predictor: dict[str, Any] = field(default_factory=dict)  # overrides of E1Config fields


class SplitTower(nn.Module):
    """MedSigLIP's vision tower split into a frozen trunk, the frozen last K blocks (teacher),
    and a trainable copy of the last K blocks (student). Both share the trunk's output."""

    def __init__(self, model_id: str, unfreeze: int, device: str):
        super().__init__()
        processor = AutoImageProcessor.from_pretrained(model_id)
        size = processor.size
        self.side = int(size.get("height") or size.get("shortest_edge"))
        self.mean: torch.Tensor
        self.std: torch.Tensor
        self.register_buffer("mean", torch.tensor(processor.image_mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(processor.image_std).view(1, 3, 1, 1))
        vision = AutoModel.from_pretrained(model_id, dtype=torch.float32).vision_model
        layers = vision.encoder.layers
        self.embeddings = vision.embeddings
        self.trunk = nn.ModuleList(layers[:-unfreeze])
        self.teacher = nn.ModuleList(layers[-unfreeze:])
        self.teacher_norm = vision.post_layernorm
        self.head = vision.head
        self.student = copy.deepcopy(self.teacher)
        self.student_norm = copy.deepcopy(self.teacher_norm)
        for p in self.parameters():
            p.requires_grad_(False)
        for p in itertools.chain(self.student.parameters(), self.student_norm.parameters()):
            p.requires_grad_(True)
        self.to(device)

    def pixels(self, images: list[np.ndarray]) -> torch.Tensor:
        x = torch.from_numpy(np.stack(images)).to(self.mean.device)
        x = x.permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=(self.side, self.side), mode="bilinear", antialias=True)
        return (x - self.mean) / self.std

    @torch.no_grad()
    def shared(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embeddings(x)
        for layer in self.trunk:
            h = layer(h, None)
        return h

    def tail(self, h: torch.Tensor, student: bool) -> torch.Tensor:
        layers, norm = (
            (self.student, self.student_norm) if student else (self.teacher, self.teacher_norm)
        )
        for layer in layers:
            h = layer(h, None)
        return norm(h)

    @torch.no_grad()
    def teacher_pooled(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.tail(self.shared(x), student=False)).float()


def grid(tokens: torch.Tensor, size: int) -> torch.Tensor:
    side = int(round(tokens.shape[1] ** 0.5))
    h = tokens.transpose(1, 2).reshape(len(tokens), -1, side, side)
    return F.adaptive_avg_pool2d(h, size).flatten(2).transpose(1, 2)


def guard(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    return (1 - F.cosine_similarity(student.float(), teacher.float(), dim=-1)).mean()


def stream(cells: list[Cell], pool: np.ndarray, cfg: E1cConfig):
    """Endless batches of fresh composites, cycling through the overlap bins. At most
    `2 * workers` chunks are in flight, so the workers never run far ahead of training."""
    e1._CELLS, e1._POOL, e1._CANVAS = cells, pool, cfg.canvas
    per = max(1, cfg.batch_size // len(BINS))
    tasks = ((b, i, per, 5000 + cfg.seed) for i in itertools.count() for b in range(len(BINS)))
    workers = mp.get_context("fork").Pool(cfg.workers)
    pending = collections.deque(
        workers.apply_async(e1._draw, (next(tasks),)) for _ in range(2 * cfg.workers)
    )
    buffer: list[tuple[int, int, Sample]] = []
    while True:
        buffer.extend(pending.popleft().get())
        pending.append(workers.apply_async(e1._draw, (next(tasks),)))
        if len(buffer) >= cfg.batch_size:
            yield buffer[: cfg.batch_size]
            buffer = buffer[cfg.batch_size :]


def label(answer: str) -> str:
    """The cell type MedGemma names, normalized: the last bolded term (MedGemma bolds its pick
    whether it writes "the most likely cell type is" or "most consistent with"), else the text
    after "most likely cell type is", else empty."""
    bold = re.findall(r"\*\*(.+?)\*\*", answer)
    if bold:
        text = bold[-1]
    else:
        found = re.search(r"most likely cell type is\s*(.+?)(?:[.\n]|$)", answer, re.IGNORECASE)
        text = found.group(1) if found else ""
    text = re.sub(r"[*_`]", "", text).strip().lower()
    return re.sub(r"^(an?|the)\s+", "", text).strip(" .")


def overlap_f1(a: str, b: str) -> float:
    """Word-overlap F1 between two answers."""
    x, y = re.findall(r"[a-z]+", a.lower()), re.findall(r"[a-z]+", b.lower())
    if not x or not y:
        return 0.0
    common = sum(min(x.count(w), y.count(w)) for w in set(x))
    if not common:
        return 0.0
    p, r = common / len(x), common / len(y)
    return 2 * p * r / (p + r)


def train(
    cfg: E1cConfig, cells, pool, train_cells, log
) -> tuple[SplitTower, HiddenCellPredictor, dict]:
    device = cfg.device
    torch.manual_seed(cfg.seed)
    tower = SplitTower(cfg.encoder, cfg.unfreeze, device)
    pcfg = E1Config(
        data_dir=cfg.data_dir, output_dir=cfg.output_dir, grid=cfg.grid, **cfg.predictor
    )
    dim = tower.teacher_norm.normalized_shape[0]
    predictor = HiddenCellPredictor(dim, dim, pcfg).to(device)
    queue = DuplicateAwareInfoNCEQueue(dim, pcfg.queue_size, pcfg.temperature).to(device)
    batches = stream(train_cells, pool, cfg)

    # standardization of the frozen target, estimated on fresh training composites
    targets = []
    for _ in range(max(1, 1024 // cfg.batch_size)):
        batch = next(batches)
        only = tower.pixels([s.only_a for _, _, s in batch])
        empty = tower.pixels([s.empty for _, _, s in batch])
        targets.append((tower.teacher_pooled(only) - tower.teacher_pooled(empty)).cpu())
    stacked = torch.cat(targets)
    t_mean, t_std = stacked.mean(0).to(device), (stacked.std(0) + 1e-6).to(device)

    opt = torch.optim.AdamW(
        [
            {
                "params": [*tower.student.parameters(), *tower.student_norm.parameters()],
                "lr": cfg.lr_tower,
            },
            {"params": predictor.parameters(), "lr": cfg.lr_predictor},
        ],
        weight_decay=0.05,
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        [cfg.lr_tower, cfg.lr_predictor],
        total_steps=cfg.steps,
        pct_start=max(0.05, 3 / cfg.steps),
    )
    history: dict[str, list[float]] = {"pred": [], "guard_full": [], "guard_only": []}
    t0 = time.time()
    for step in range(1, cfg.steps + 1):
        batch = next(batches)
        n = len(batch)
        full = tower.pixels([s.full for _, _, s in batch])
        only = tower.pixels([s.only_a for _, _, s in batch])
        empty = tower.pixels([s.empty for _, _, s in batch])
        boxes = torch.tensor([s.box_a for _, _, s in batch], dtype=torch.float32, device=device)
        gids = torch.tensor([c for _, c, _ in batch], device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            h = tower.shared(torch.cat([full, only]))
            with torch.no_grad():
                t_tokens = tower.tail(h, student=False)
                y = (
                    tower.head(t_tokens[n:]).float() - tower.teacher_pooled(empty) - t_mean
                ) / t_std
            s_tokens = tower.tail(h, student=True)
            pred = predictor(grid(s_tokens[:n], cfg.grid), boxes).float()
        loss_pred = 0.5 * F.mse_loss(pred, y) + 0.5 * queue(pred, y, gids)
        g_full, g_only = guard(s_tokens[:n], t_tokens[:n]), guard(s_tokens[n:], t_tokens[n:])
        loss = loss_pred + cfg.guard_weight * 0.5 * (g_full + g_only)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
        opt.step()
        sched.step()
        history["pred"].append(float(loss_pred.detach()))
        history["guard_full"].append(float(g_full.detach()))
        history["guard_only"].append(float(g_only.detach()))
        if step % cfg.log_every == 0:
            recent = {k: float(np.mean(v[-cfg.log_every :])) for k, v in history.items()}
            log(step, {f"train/{k}": v for k, v in recent.items()})
            rate = step / (time.time() - t0)
            print(
                f"step {step}/{cfg.steps} "
                + " ".join(f"{k} {v:.4f}" for k, v in recent.items())
                + f" ({rate:.2f} steps/s)",
                flush=True,
            )
    stats = {"t_mean": t_mean, "t_std": t_std}
    return tower, predictor, stats


@torch.no_grad()
def evaluate(cfg: E1cConfig, tower: SplitTower, predictor: HiddenCellPredictor, stats, samples):
    """S0 retrieval on the S0 test samples, and token drift of the student on test images."""
    tower.eval()
    predictor.eval()
    preds, goals, drift_full, drift_only = [], [], [], []
    boxes_all = np.array([s.box_a for _, s in samples], np.float32)
    for start in range(0, len(samples), 32):
        chunk = [s for _, s in samples[start : start + 32]]
        full = tower.pixels([s.full for s in chunk])
        only = tower.pixels([s.only_a for s in chunk])
        empty = tower.pixels([s.empty for s in chunk])
        n = len(chunk)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.device == "cuda"):
            h = tower.shared(torch.cat([full, only]))
            t_tokens = tower.tail(h, student=False)
            s_tokens = tower.tail(h, student=True)
            box = torch.from_numpy(boxes_all[start : start + n]).to(cfg.device)
            pred = predictor(grid(s_tokens[:n], cfg.grid), box).float()
            target = tower.head(t_tokens[n:]).float() - tower.teacher_pooled(empty)
        preds.append((pred * stats["t_std"]).cpu().numpy())
        goals.append((target - stats["t_mean"]).cpu().numpy())
        drift_full.append(
            F.cosine_similarity(s_tokens[:n].float(), t_tokens[:n].float(), -1).mean(1).cpu()
        )
        drift_only.append(
            F.cosine_similarity(s_tokens[n:].float(), t_tokens[n:].float(), -1).mean(1).cpu()
        )
    names = [bin_name(b) for b in BINS]
    data = {
        "bin": np.array([names.index(b) for b, _ in samples]),
        "cell": np.array([s.cell_a for _, s in samples]),
    }
    return {
        "predictor": scores(np.concatenate(preds), np.concatenate(goals), data),
        "token_cosine_to_original": {
            "full": float(torch.cat(drift_full).mean()),
            "only_a": float(torch.cat(drift_only).mean()),
            "full_min": float(torch.cat(drift_full).min()),
        },
    }


@torch.no_grad()
def readout(cfg: E1cConfig, tower: SplitTower, samples) -> dict:
    """MedGemma 1.5 on the same prompt: original tower on the true cell (reference), original
    tower on the full composite (base), swapped tower on the full composite (swap), and swapped
    tower on the true cell (clean, to see that ordinary reading survives the swap)."""
    from transformers import AutoProcessor, Gemma3ForConditionalGeneration

    student = {
        "layers": copy.deepcopy(tower.student).cpu().state_dict(),
        "norm": copy.deepcopy(tower.student_norm).cpu().state_dict(),
    }
    proc = AutoProcessor.from_pretrained(cfg.llm)
    model = Gemma3ForConditionalGeneration.from_pretrained(cfg.llm, dtype=torch.bfloat16)
    model = model.to(cfg.device).eval()
    tower_module = model.model.vision_tower
    vision = getattr(tower_module, "vision_model", tower_module)
    tail = vision.encoder.layers[-cfg.unfreeze :]
    original = {
        "layers": copy.deepcopy(nn.ModuleList(tail)).cpu().state_dict(),
        "norm": copy.deepcopy(vision.post_layernorm).cpu().state_dict(),
    }
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    text = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

    def use(weights: dict) -> None:
        nn.ModuleList(tail).load_state_dict(weights["layers"])
        vision.post_layernorm.load_state_dict(weights["norm"])

    def answer(image: np.ndarray) -> str:
        inputs = proc(text=text, images=[Image.fromarray(image)], return_tensors="pt").to(
            cfg.device
        )
        ids = model.generate(**inputs, max_new_tokens=120, do_sample=False)
        return proc.decode(ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()

    rows = []
    for _, s in samples:
        row: dict[str, Any] = {"cell_a": s.cell_a, "ratio": s.ratio}
        use(original)
        row["reference"], row["base"] = answer(s.only_a), answer(s.full)
        use(student)
        row["swap"], row["clean"] = answer(s.full), answer(s.only_a)
        rows.append(row)
    use(original)
    with (cfg.output_dir / "readout.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    def agree(key: str) -> dict[str, float]:
        return {
            "label_match": float(np.mean([label(r[key]) == label(r["reference"]) for r in rows])),
            "word_f1": float(np.mean([overlap_f1(r[key], r["reference"]) for r in rows])),
        }

    return {"n": len(rows), **{k: agree(k) for k in ("base", "swap", "clean")}}


def run_e1c(cfg: E1cConfig) -> dict:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    run = None
    if os.environ.get("RUNTRACK_URL"):
        from runtrack import Client

        config = json.loads(json.dumps(asdict(cfg), default=str))
        config["source"] = src = source()
        revision = src.get("sha", "") + ("-dirty" if src.get("dirty") else "")
        run = Client(os.environ["RUNTRACK_URL"]).start(
            PROJECT,
            cfg.output_dir.name,
            model=f"{cfg.encoder}+{cfg.llm}",
            revision=revision,
            config=config,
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
        train_cells, test_cells = split_by_image(cells, cfg.test_fraction, cfg.seed)
        print(f"{len(train_cells)} train cells, {len(test_cells)} test cells", flush=True)
        tower, predictor, stats = train(cfg, cells, pool, train_cells, log)
        torch.save(
            {
                "student": tower.student.state_dict(),
                "student_norm": tower.student_norm.state_dict(),
                "predictor": predictor.state_dict(),
                "unfreeze": cfg.unfreeze,
            },
            cfg.output_dir / f"e1c_seed{cfg.seed}.pt",
        )
        samples = build_samples(
            test_cells,
            pool,
            cfg.test_per_bin,
            ProbeConfig(cfg.data_dir, cfg.output_dir),
            2 * cfg.seed + 1,
        )
        result = evaluate(cfg, tower, predictor, stats, samples)
        print(
            json.dumps(
                {"all": result["predictor"]["all"], "drift": result["token_cosine_to_original"]}
            )
        )
        heavy = [bin_name(b) for b in BINS[-2:]]
        picked = [
            x for b in heavy for x in [s for s in samples if s[0] == b][: cfg.readout_per_bin]
        ]
        del predictor
        torch.cuda.empty_cache()
        result["readout"] = readout(cfg, tower, picked)
        print(json.dumps({"readout": result["readout"]}))
        results = {"config": json.loads(json.dumps(asdict(cfg), default=str)), **result}
        (cfg.output_dir / "results.json").write_text(json.dumps(results, indent=1))
        log(cfg.steps + 1, scalars(result))
    except BaseException as error:
        if run is not None:
            status = "cancelled" if isinstance(error, KeyboardInterrupt) else "failed"
            run.finish(status, error="".join(traceback.format_exception(error)))
        raise
    if run is not None:
        run.finish()
    return results
