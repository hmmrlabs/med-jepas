"""What does the E4 slide-JEPA predictor learn? Train it on a frozen tower, then run it on
held-out CRIC windows against simple baselines. Saves the predictor, numbers and one figure.

The E4 runs did not save their predictor. MedSigLIP is gated, so --encoder defaults to the
open SigLIP of the same size; pass google/medsiglip-448 where it is available.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from med_jepa import e3
from med_jepa.e1c import SplitTower
from med_jepa.slide_jepa import (
    MaskedPredictor,
    SlideJepaConfig,
    Windows,
    gather,
    masks,
    pretraining_slides,
)

p = argparse.ArgumentParser()
p.add_argument("--assets", type=Path, default=Path("/var/tmp/jepas-assets"))
p.add_argument("--output-dir", type=Path, required=True)
p.add_argument("--encoder", default="google/siglip-so400m-patch14-384")
p.add_argument("--steps", type=int, default=1000)
p.add_argument("--eval-windows", type=int, default=256)
a = p.parse_args()
a.output_dir.mkdir(parents=True, exist_ok=True)

cfg = SlideJepaConfig(
    output_dir=a.output_dir,
    ccedd_dir=a.assets / "cx22/unpacked/CCEDD/png_src/png",
    cric_dir=a.assets / "cric/raw",
    sipakmed_dir=a.assets / "sipakmed/unpacked",
    encoder=a.encoder,
    steps=a.steps,
)
torch.manual_seed(0)
device = "cuda"
paths, counts = pretraining_slides(cfg)
print("slides", len(paths), counts, flush=True)
windows = Windows(paths, cfg)
tower = SplitTower(cfg.encoder, cfg.unfreeze, device)
dim = tower.teacher_norm.normalized_shape[0]
n = tower.side // tower.embeddings.patch_size
predictor = MaskedPredictor(dim, n, cfg).to(device)


def norm(x):
    return F.layer_norm(x.float(), (dim,))


@torch.no_grad()
def encode(x, ctx_idx):
    """Frozen tower: all tokens of the full window, and tokens of the visible patches alone."""
    emb = tower.embeddings(x)
    full, part = emb, gather(emb, ctx_idx)
    for layer in tower.trunk:
        full, part = layer(full, None), layer(part, None)
    return tower.tail(full, student=False), tower.tail(part, student=False)


opt = torch.optim.AdamW(predictor.parameters(), lr=cfg.lr_predictor, weight_decay=0.05)
sched = torch.optim.lr_scheduler.OneCycleLR(
    opt, cfg.lr_predictor, total_steps=cfg.steps, pct_start=min(0.3, max(0.05, 3 / cfg.steps))
)
rng = np.random.default_rng(1)
recent = []
for step in range(1, cfg.steps + 1):
    x = tower.pixels(windows(cfg.batch_size))
    ctx, tgt = (t.to(device) for t in masks(rng, len(x), n, cfg))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        full, part = encode(x, ctx)
        loss = F.mse_loss(predictor(part, ctx, tgt).float(), norm(gather(full, tgt)))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(predictor.parameters(), 1.0)
    opt.step()
    sched.step()
    recent.append(float(loss.detach()))
    if step % 50 == 0 or step == cfg.steps:
        print(f"step {step}/{cfg.steps} jepa {np.mean(recent[-50:]):.4f}", flush=True)
torch.save(predictor.state_dict(), a.output_dir / "predictor.pt")
predictor.eval()

# CRIC slides that pretraining never saw
seen = {str(q) for q in paths}
held = sorted({str(c.path) for c in e3.load_cric(cfg.cric_dir, 80.0)} - seen)[:40]
probe = Windows([], cfg)
probe.slides = [np.asarray(Image.open(q).convert("RGB")) for q in held]
probe.rng = np.random.default_rng(7)
images = probe(a.eval_windows)
rng = np.random.default_rng(8)

sums: dict = {}
by_distance: dict = {}
examples = []


def add(name, key, values):
    sums.setdefault(name, {}).setdefault(key, []).append(values.flatten().float().cpu())


for start in range(0, len(images), 32):
    batch = images[start : start + 32]
    x = tower.pixels(batch)
    ctx, tgt = (t.to(device) for t in masks(rng, len(x), n, cfg))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        full, part = encode(x, ctx)
        pred = predictor(part, ctx, tgt).float()
        other = predictor(part.roll(1, 0), ctx.roll(1, 0), tgt).float()
    full, part = norm(full), norm(part)
    y = gather(full, tgt)
    pos = torch.stack([ctx // n, ctx % n], -1).float(), torch.stack([tgt // n, tgt % n], -1).float()
    dist = torch.cdist(pos[1], pos[0], p=float("inf"))
    nearest, which = dist.min(-1)
    mean = full.mean(1, keepdim=True)
    guesses = {
        "predictor": pred,
        "predictor, another window's context": other,
        "average visible patch": part.mean(1, keepdim=True).expand_as(y),
        "copy nearest visible patch": gather(part, which),
        "zero": torch.zeros_like(y),
    }
    for name, guess in guesses.items():
        err = (guess - y).square().mean(-1)
        add(name, "mse", err)
        # what is particular to a patch: remove the window's mean token from both
        g, t = F.normalize(guess - mean, dim=-1), F.normalize(y - mean, dim=-1)
        add(name, "residual_cosine", (g * t).sum(-1))
        hit = (g @ t.transpose(1, 2)).argmax(-1) == torch.arange(y.shape[1], device=device)
        add(name, "right_patch_top1", hit)
        for d in nearest.unique().tolist():
            by_distance.setdefault(name, {}).setdefault(int(d), []).append(err[nearest == d].cpu())
    if start == 0:
        examples = [(batch[i], full[i].cpu(), tgt[i].cpu(), pred[i].cpu()) for i in range(3)]
    n_targets = tgt.shape[1]

results = {
    "encoder": a.encoder,
    "steps": a.steps,
    "eval_windows": len(images),
    "held_out_slides": len(held),
    "chance_top1": 1 / n_targets,
    "train_loss_last50": float(np.mean(recent[-50:])),
    "methods": {
        m: {k: float(torch.cat(v).mean()) for k, v in d.items()} for m, d in sums.items()
    },
    "mse_by_distance_in_patches": {
        m: {k: float(torch.cat(v).mean()) for k, v in sorted(d.items())}
        for m, d in by_distance.items()
    },
}
(a.output_dir / "results.json").write_text(json.dumps(results, indent=1))
print(json.dumps(results, indent=1))

# figure: window with hidden patches, true features, predicted features (3-component PCA as RGB)
stack = torch.cat([e[1] for e in examples])
centre = stack.mean(0)
_, _, v = torch.pca_lowrank(stack - centre, q=3, center=False)
low, high = ((stack - centre) @ v).quantile(0.02, 0), ((stack - centre) @ v).quantile(0.98, 0)


def colour(tokens):
    c = (((tokens - centre) @ v - low) / (high - low)).clamp(0, 1)
    img = Image.fromarray((c.reshape(n, n, 3).numpy() * 255).astype(np.uint8))
    return img.resize((384, 384), Image.Resampling.NEAREST)


sheet = Image.new("RGB", (3 * 392, 3 * 392 + 30), "white")
draw = ImageDraw.Draw(sheet)
for col, title in enumerate(["input (grey = hidden)", "true features", "predicted in hidden"]):
    draw.text((col * 392 + 8, 8), title, fill="black")
for row, (image, full, tgt, pred) in enumerate(examples):
    shown = Image.fromarray(image).resize((384, 384))
    mask = np.zeros(n * n, np.uint8)
    mask[tgt.numpy()] = 190
    mask = Image.fromarray(mask.reshape(n, n)).resize((384, 384), Image.Resampling.NEAREST)
    shown.paste((128, 128, 128), (0, 0), mask)
    filled = full.clone()
    filled[tgt] = pred
    for col, img in enumerate([shown, colour(full), colour(filled)]):
        sheet.paste(img, (col * 392, 30 + row * 392))
sheet.save(a.output_dir / "predictions.png")
