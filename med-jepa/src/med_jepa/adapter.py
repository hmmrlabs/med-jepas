"""E4 arm 2 and the shared MedGemma harness: a "look here" token for MedGemma 1.5 on CRIC
(docs/e1-e3-plan.md).

MedGemma sees the 512 px CRIC window around a cell at 896 px and a multiple-choice prompt with
the six Bethesda classes as options A to F. The model turn is opened with "Answer:" and the class
is read from the logits of the six letter tokens that follow. One adapter maps a vector to an
offset added to the embedding of the word "cell" in the prompt; its last layer starts at zero,
so every arm starts as the zero-shot model. The LLM and both towers stay frozen. Arms differ
only in the vector:

    zero_shot   no adapter
    constant    a constant vector (label training, no cell information)
    box_frozen  box-pooled tokens of frozen MedSigLIP-448 (arm 2: location, no JEPA)
    box_jepa    box-pooled tokens of the slide-JEPA student tower (arm 1)

MedGemma's soft image tokens do not depend on the arm, so they are computed once and cached.
"""

import json
import os
import time
import traceback
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from med_jepa import e3
from med_jepa.tracking import PROJECT, source

CLASSES = (
    ("NILM", "Negative for intraepithelial lesion"),
    ("ASC-US", "ASC-US"),
    ("LSIL", "LSIL"),
    ("ASC-H", "ASC-H"),
    ("HSIL", "HSIL"),
    ("SCC", "SCC"),
)
LETTERS = (" A", " B", " C", " D", " E", " F")
ANSWER = "Answer:"  # opens the model turn, so the next token is the letter (98% of the mass)
PROMPT = (
    "This is a conventional Pap smear image. Classify the cell at the centre of the image "
    "using the Bethesda system.\n"
    "A. NILM (negative for intraepithelial lesion or malignancy)\n"
    "B. ASC-US (atypical squamous cells of undetermined significance)\n"
    "C. LSIL (low-grade squamous intraepithelial lesion)\n"
    "D. ASC-H (atypical squamous cells, cannot exclude HSIL)\n"
    "E. HSIL (high-grade squamous intraepithelial lesion)\n"
    "F. SCC (squamous cell carcinoma)\n"
    "Answer with the letter only."
)


@dataclass
class AdapterConfig:
    cric_dir: Path
    output_dir: Path
    box_caches: dict[str, Path] = field(default_factory=dict)  # arm name -> E3 gate npz
    llm: str = "google/medgemma-1.5-4b-it"
    window: int = 512
    image_side: int = 896
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    steps: int = 1000
    batch_size: int = 8
    lr: float = 3e-4
    hidden: int = 1024
    eval_every: int = 250
    val_per_class: int = 150
    grid: int = 16
    device: str = "cuda"


class Harness:
    """Frozen MedGemma 1.5 with a fixed prompt, scoring the six option letters."""

    def __init__(self, cfg: AdapterConfig):
        from transformers import AutoProcessor, Gemma3ForConditionalGeneration

        self.cfg = cfg
        self.proc = AutoProcessor.from_pretrained(cfg.llm)
        model = Gemma3ForConditionalGeneration.from_pretrained(cfg.llm, dtype=torch.bfloat16)
        self.model = model.to(cfg.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        messages = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}
        ]
        text = self.proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        text += ANSWER
        blank = Image.new("RGB", (cfg.image_side, cfg.image_side))
        inputs = self.proc(text=text, images=[blank], return_tensors="pt")
        ids = inputs["input_ids"][0]
        config = self.model.config
        self.image_pos = torch.nonzero(ids == config.image_token_id).flatten()
        tok = self.proc.tokenizer
        cell = tok.encode(" cell", add_special_tokens=False)
        assert len(cell) == 1, cell
        after = torch.nonzero(ids == cell[0]).flatten()
        self.cell_pos = int(after[after > self.image_pos.max()][0])
        letters = [tok.encode(c, add_special_tokens=False) for c in LETTERS]
        assert all(len(x) == 1 for x in letters), letters
        self.letter_ids = torch.tensor([x[0] for x in letters], device=cfg.device)
        clean = ids.clone()
        if config.image_token_id >= self.model.model.vocab_size:
            clean[ids == config.image_token_id] = 0
        embed = self.model.get_input_embeddings()
        with torch.no_grad():
            self.base = embed(clean[None].to(cfg.device))  # scaled, as Gemma 3 feeds them
        self.scale = float(self.base[0, self.cell_pos].float().norm())
        self.mask = inputs["attention_mask"].to(cfg.device)
        self.types = inputs["token_type_ids"].to(cfg.device)
        self.dim = self.base.shape[-1]
        self.head = self.model.lm_head.weight[self.letter_ids]
        self.softcap = getattr(config.get_text_config(), "final_logit_softcapping", None)
        processor = self.proc.image_processor
        self.mean = torch.tensor(processor.image_mean, device=cfg.device).view(1, 3, 1, 1)
        self.std = torch.tensor(processor.image_std, device=cfg.device).view(1, 3, 1, 1)

    @torch.no_grad()
    def soft_tokens(self, images: list[np.ndarray]) -> torch.Tensor:
        x = torch.from_numpy(np.stack(images)).to(self.cfg.device).permute(0, 3, 1, 2)
        x = ((x.float() / 255.0 - self.mean) / self.std).to(torch.bfloat16)
        return self.model.model.get_image_features(pixel_values=x).pooler_output

    def letters(self, soft: torch.Tensor, offset: torch.Tensor | None) -> torch.Tensor:
        """Logits of A to F. `soft` is (B, 256, D) image tokens, `offset` (B, D) or None."""
        n = len(soft)
        x = self.base.expand(n, -1, -1).clone()
        x[:, self.image_pos] = soft.to(x.dtype)
        if offset is not None:
            x[:, self.cell_pos] = x[:, self.cell_pos] + offset.to(x.dtype)
        out = self.model.model(
            inputs_embeds=x,
            attention_mask=self.mask.expand(n, -1),
            token_type_ids=self.types.expand(n, -1),
        )
        logits = out.last_hidden_state[:, -1].float() @ self.head.float().T
        if self.softcap:
            logits = torch.tanh(logits / self.softcap) * self.softcap
        return logits


class Adapter(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, hidden: int, scale: float):
        super().__init__()
        self.last = nn.Linear(hidden, dim_out)
        self.net = nn.Sequential(
            nn.LayerNorm(dim_in), nn.Linear(dim_in, hidden), nn.GELU(), self.last
        )
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)
        self.scale = scale / dim_out**0.5  # output norm comparable to a prompt token's embedding

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        return self.net(v) * self.scale


def cache_soft_tokens(cfg: AdapterConfig, harness: Harness, cells) -> np.ndarray:
    """MedGemma's 256 soft tokens for every cell's window, as a float16 memmap on disk."""
    path = cfg.output_dir / f"soft_w{cfg.window}.f16"
    shape = (len(cells), 256, harness.dim)
    done = path.with_suffix(".done")
    if done.exists():
        return np.memmap(path, np.float16, "r", shape=shape)
    out = np.memmap(path, np.float16, "w+", shape=shape)
    order = sorted(range(len(cells)), key=lambda i: str(cells[i].path))
    loaded: tuple[Path | None, np.ndarray | None] = (None, None)
    for start in range(0, len(order), 16):
        idx = order[start : start + 16]
        images = []
        for i in idx:
            if loaded[0] != cells[i].path:
                loaded = (cells[i].path, np.asarray(Image.open(cells[i].path).convert("RGB")))
            assert loaded[1] is not None
            images.append(e3.window(loaded[1], cells[i], cfg.window, cfg.image_side)[0])
        soft = harness.soft_tokens(images).float().cpu().numpy().astype(np.float16)
        out[idx] = soft
        if start % 1024 == 0:
            print(f"  soft tokens {start + len(idx)}/{len(order)}", flush=True)
    out.flush()
    done.touch()
    return np.memmap(path, np.float16, "r", shape=shape)


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    out: dict = dict(e3.metrics(y, pred, len(CLASSES)))
    out["predicted"] = {CLASSES[c][0]: int((pred == c).sum()) for c in range(len(CLASSES))}
    out["recall"] = {
        CLASSES[c][0]: float(((pred == c) & (y == c)).sum() / max(1, (y == c).sum()))
        for c in range(len(CLASSES))
    }
    return out


@torch.no_grad()
def predict(harness, soft, idx, vectors, adapter, batch: int = 16) -> np.ndarray:
    out = []
    for s in range(0, len(idx), batch):
        part = np.sort(idx[s : s + batch])
        x = torch.from_numpy(np.asarray(soft[part])).to(harness.cfg.device)
        offset = None
        if adapter is not None:
            offset = adapter(torch.from_numpy(vectors[part]).to(harness.cfg.device))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = harness.letters(x, offset)
        out.append((part, logits.argmax(1).cpu().numpy()))
    pred = np.empty(len(soft), np.int64)
    for part, p in out:
        pred[part] = p
    return pred[np.sort(idx)]


def val_subset(y: np.ndarray, sides: np.ndarray, per_class: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(y):
        idx = np.flatnonzero((sides == 1) & (y == c))
        keep.append(rng.permutation(idx)[:per_class])
    return np.sort(np.concatenate(keep))


def train_arm(cfg, harness, soft, vectors, y, sides, seed, log, name) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    adapter = Adapter(vectors.shape[1], harness.dim, cfg.hidden, harness.scale).to(cfg.device)
    opt = torch.optim.AdamW(adapter.parameters(), lr=cfg.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, cfg.lr, total_steps=cfg.steps, pct_start=max(0.05, 3 / cfg.steps)
    )
    by_class = [np.flatnonzero((sides == 0) & (y == c)) for c in range(len(CLASSES))]
    by_class = [c for c in by_class if len(c)]
    val = val_subset(y, sides, cfg.val_per_class, seed)
    best = (-1.0, 0, {k: v.clone() for k, v in adapter.state_dict().items()})
    losses: list[float] = []
    t0 = time.time()
    for step in range(1, cfg.steps + 1):
        picks = np.array(
            [rng.choice(by_class[rng.integers(len(by_class))]) for _ in range(cfg.batch_size)]
        )
        x = torch.from_numpy(np.asarray(soft[np.sort(picks)])).to(cfg.device)
        order = np.argsort(picks, kind="stable")
        target = torch.from_numpy(y[picks[order]]).to(cfg.device)
        v = torch.from_numpy(vectors[picks[order]]).to(cfg.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = harness.letters(x, adapter(v))
        loss = F.cross_entropy(logits, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss.detach()))
        if step % cfg.eval_every == 0 or step == cfg.steps:
            adapter.eval()
            score = e3.metrics(y[val], predict(harness, soft, val, vectors, adapter), len(CLASSES))
            adapter.train()
            if score["balanced_acc"] > best[0]:
                best = (
                    score["balanced_acc"],
                    step,
                    {k: v.clone() for k, v in adapter.state_dict().items()},
                )
            recent = float(np.mean(losses[-cfg.eval_every :]))
            log(
                step,
                {
                    f"{name}/seed{seed}/loss": recent,
                    f"{name}/seed{seed}/val": score["balanced_acc"],
                },
            )
            print(
                f"  {name} seed {seed} step {step}/{cfg.steps} loss {recent:.3f} "
                f"val {score['balanced_acc']:.3f} ({step / (time.time() - t0):.2f} steps/s)",
                flush=True,
            )
    adapter.load_state_dict(best[2])
    adapter.eval()
    return {"adapter": adapter, "val_balanced_acc": best[0], "best_step": best[1]}


def run_adapter(cfg: AdapterConfig) -> dict:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    run = None
    if os.environ.get("RUNTRACK_URL"):
        from runtrack import Client

        config = json.loads(json.dumps(asdict(cfg), default=str))
        config["source"] = src = source()
        revision = src.get("sha", "") + ("-dirty" if src.get("dirty") else "")
        run = Client(os.environ["RUNTRACK_URL"]).start(
            PROJECT, cfg.output_dir.name, model=cfg.llm, revision=revision, config=config
        )

    def log(step: int, metrics: dict[str, float]) -> None:
        if run is not None:
            run.log(step, metrics=metrics)

    try:
        cells = e3.load_cric(cfg.cric_dir, 80.0)
        names = [c[1] for c in CLASSES]
        y = np.array([names.index(c.label) for c in cells])
        crowded = np.array([c.crowded for c in cells])
        harness = Harness(cfg)
        soft = cache_soft_tokens(cfg, harness, cells)
        vectors: dict[str, np.ndarray] = {"constant": np.ones((len(cells), 8), np.float32)}
        for arm, path in cfg.box_caches.items():
            if not Path(path).exists():
                print(f"skipping {arm}: {path} not found", flush=True)
                continue
            data = np.load(path)
            assert len(data["box"]) == len(cells), (arm, len(data["box"]))
            vectors[arm] = e3.box_pool(data["tokens"], data["box"], cfg.grid)
        results: dict = {
            "config": json.loads(json.dumps(asdict(cfg), default=str)),
            "classes": dict(Counter(CLASSES[c][0] for c in y)),
            "by_seed": {},
        }
        out_path = cfg.output_dir / "results.json"
        for seed in cfg.seeds:
            sides = e3.split([c.slide for c in cells], seed)
            test = np.flatnonzero(sides == 2)
            row: dict = {}

            def score(pred: np.ndarray, test: np.ndarray = test) -> dict:
                m = metrics(y[test], pred)
                for g, mask in (("crowded", crowded[test]), ("isolated", ~crowded[test])):
                    m[g] = e3.metrics(y[test][mask], pred[mask], len(CLASSES))["balanced_acc"]
                return m

            row["zero_shot"] = score(predict(harness, soft, test, vectors["constant"], None))
            print(f"seed {seed} zero_shot {json.dumps(row['zero_shot'])}", flush=True)
            for arm, vec in vectors.items():
                trained = train_arm(cfg, harness, soft, vec, y, sides, seed, log, arm)
                row[arm] = {
                    **score(predict(harness, soft, test, vec, trained["adapter"])),
                    "val_balanced_acc": trained["val_balanced_acc"],
                    "best_step": trained["best_step"],
                }
                print(f"seed {seed} {arm} {json.dumps(row[arm])}", flush=True)
                torch.save(trained["adapter"].state_dict(), cfg.output_dir / f"{arm}_seed{seed}.pt")
            results["by_seed"][seed] = row
            out_path.write_text(json.dumps(results, indent=1))
        results["summary"] = {
            arm: {
                key: (
                    float(np.mean([results["by_seed"][s][arm][key] for s in cfg.seeds])),
                    float(np.std([results["by_seed"][s][arm][key] for s in cfg.seeds])),
                )
                for key in ("balanced_acc", "macro_f1", "crowded", "isolated")
            }
            for arm in results["by_seed"][cfg.seeds[0]]
        }
        out_path.write_text(json.dumps(results, indent=1))
        for arm, s in results["summary"].items():
            print(f"{arm}: balanced acc {s['balanced_acc'][0]:.3f} +- {s['balanced_acc'][1]:.3f}")
            log(cfg.steps + 1, {f"test/{arm}/balanced_acc": s["balanced_acc"][0]})
    except BaseException as error:
        if run is not None:
            status = "cancelled" if isinstance(error, KeyboardInterrupt) else "failed"
            run.finish(status, error="".join(traceback.format_exception(error)))
        raise
    if run is not None:
        run.finish()
    return results
