import numpy as np
import torch

from med_jepa import audit, dials


def test_panels_follow_the_rule_and_cover_b():
    gen = torch.Generator().manual_seed(0)
    lab = dials.labels(gen, 64, "cpu")
    assert torch.equal(lab["b"], (lab["a"] + lab["light"]) % 8)
    full = dials.render(lab, gen, 8, None, jitter=0, noise=0.0)
    covered = dials.render(lab, gen, 8, torch.ones(64, dtype=torch.bool), jitter=0, noise=0.0)
    assert full.shape == (64, 3, 64, 64)
    left = (slice(None), slice(None), slice(14, 42), slice(2, 30))
    right = (slice(None), slice(None), slice(14, 42), slice(34, 62))
    assert torch.allclose(full[left], covered[left])
    assert torch.allclose(covered[right], torch.full_like(covered[right], 0.45))
    assert not torch.allclose(full[right], covered[right])


def test_light_colour_matches_label():
    gen = torch.Generator().manual_seed(1)
    lab = dials.labels(gen, 32, "cpu")
    img = dials.render(lab, gen, 8, None, jitter=0, noise=0.0)
    y, x = int(dials.LIGHT[0]), int(dials.LIGHT[1])
    red = img[:, 0, y, x] > img[:, 1, y, x]
    assert torch.equal(red, lab["light"].bool())


def test_sigreg_prefers_gaussian_to_collapse():
    gen = torch.Generator().manual_seed(0)
    good = torch.randn(512, 32, generator=gen)
    collapsed = torch.zeros(512, 32) + 0.01 * torch.randn(512, 32, generator=gen)
    assert dials.sigreg(good, 64, gen) < dials.sigreg(collapsed, 64, gen)


def test_tiny_arms_run_on_cpu(tmp_path):
    cfg = dials.DialsConfig(
        output_dir=tmp_path,
        steps=3,
        batch_size=16,
        warmup=1,
        dim=32,
        depth=1,
        heads=2,
        proj_dim=16,
        sigreg_slices=8,
        log_every=1,
        device="cpu",
    )
    for arm in dials.ARMS:
        enc = dials.train_arm(arm, (8, 1.0), 0, cfg, lambda row: None)
        x = dials.render(
            dials.labels(torch.Generator().manual_seed(2), 8, "cpu"),
            torch.Generator().manual_seed(2),
            8,
        )
        out = dials.embed(enc, x, cfg.dim)
        assert out["grid2"].shape == (8, 4 * cfg.dim)


def test_ridge_r2_is_one_for_a_linear_map_and_low_for_noise():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 20)).astype(np.float32)
    sides = np.repeat([0, 1, 2], 200)
    y = x @ rng.normal(size=(20, 5)).astype(np.float32)
    assert audit.ridge_r2(x, y, sides, "cpu")["r2"] > 0.99
    noise = rng.normal(size=(600, 5)).astype(np.float32)
    assert audit.ridge_r2(x, noise, sides, "cpu")["r2"] < 0.05


def test_rankme_counts_dimensions():
    rng = np.random.default_rng(0)
    full = rng.normal(size=(2000, 16)).astype(np.float32)
    low = full[:, :2] @ rng.normal(size=(2, 16)).astype(np.float32)
    assert audit.rankme(full, "cpu") > 14
    assert audit.rankme(low, "cpu") < 2.5


def test_faint_light_is_close_to_grey():
    gen = torch.Generator().manual_seed(3)
    lab = dials.labels(gen, 16, "cpu")
    img = dials.render(lab, gen, 3, None, jitter=0, noise=0.0, contrast=0.15)
    y, x = int(dials.LIGHT[0]), int(dials.LIGHT[1])
    assert (img[:, :, y, x] - 0.45).abs().max() < 0.07
    red = img[:, 0, y, x] > img[:, 1, y, x]
    assert torch.equal(red, lab["light"].bool())


def test_mlp_probe_computes_the_and_that_a_linear_probe_cannot():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 8, 3000)
    light = rng.integers(0, 2, 3000)
    x = np.c_[np.eye(8)[a], light].astype(np.float32)
    y = (a + light) % 8
    sides = np.repeat([0, 1, 2], 1000)
    assert dials.mlp_probe(x, y, sides, 8, "cpu") > 0.95
