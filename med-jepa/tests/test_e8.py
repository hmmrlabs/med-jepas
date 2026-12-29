import json

import torch
from torch import nn

from med_jepa.e8 import report
from med_jepa.slide_jepa import (
    MaskedPredictor,
    SlideJepaConfig,
    masked_embeddings,
    patchify,
    rankme,
)


def test_patchify_matches_the_tower_token_order():
    x = torch.randn(1, 3, 42, 42)
    x[0, :, 14:28, 28:42] = 5.0 + torch.arange(14.0)  # row 1, column 2 of a 3 x 3 grid
    p = patchify(x, 14)
    assert p.shape == (1, 9, 3 * 14 * 14)
    conv = nn.Conv2d(3, 1, 14, 14, bias=False)
    nn.init.constant_(conv.weight, 1.0)
    order = conv(x).flatten(2).transpose(1, 2)[0, :, 0]
    assert int(order.argmax()) == 5
    assert torch.allclose(p[0, 5].mean(), torch.tensor(0.0), atol=1e-5)
    assert torch.allclose(p[0, 5].std(), torch.tensor(1.0), atol=1e-3)


def test_masked_embeddings_keep_position():
    dim, n = 8, 4
    emb = nn.Module()
    emb.patch_embedding = nn.Conv2d(3, dim, 2, 2)
    emb.position_embedding = nn.Embedding(n * n, dim)
    emb.register_buffer("position_ids", torch.arange(n * n)[None])
    x = torch.randn(2, 3, 2 * n, 2 * n)
    hide = torch.zeros(2, n * n, dtype=torch.bool)
    hide[0, 3] = True
    token = torch.randn(1, 1, dim)
    h = masked_embeddings(emb, x, hide, token)
    pos = emb.position_embedding.weight
    plain = emb.patch_embedding(x).flatten(2).transpose(1, 2) + pos
    assert torch.allclose(h[0, 3], token[0, 0] + pos[3])
    assert torch.allclose(h[0, 2], plain[0, 2])
    assert torch.allclose(h[1], plain[1])


def test_pixel_decoder_shape():
    cfg = SlideJepaConfig(output_dir=None, width=16, heads=2, depth=1)  # type: ignore[arg-type]
    dec = MaskedPredictor(32, 4, cfg, out_dim=12, depth=1)
    ctx = torch.randn(2, 5, 32)
    out = dec(ctx, torch.arange(5).expand(2, -1), torch.tensor([[6, 7], [8, 9]]))
    assert out.shape == (2, 2, 12)


def test_rankme_counts_dimensions():
    z = torch.zeros(500, 16)
    z[:, :3] = torch.randn(500, 3)
    assert 2.5 < rankme(z) < 3.01


def test_e8_report_rule(tmp_path):
    def gate(dir_, box):
        dir_.mkdir(parents=True)
        s = {
            f"cric/w{w}/multiclass/box/balanced_acc": [box - 0.01 * (w != 512), 0.016]
            for w in (256, 384, 512)
        }
        (dir_ / "summary.json").write_text(json.dumps(s))

    gate(tmp_path / "e3_gate", 0.681)
    audit = {"frozen/probes/herlev_transfer/meanpool": [0.747, 0.031]}
    for seed, box in enumerate((0.70, 0.71, 0.72)):
        name = f"e8_mim_s{seed}"
        gate(tmp_path / f"{name}_gate", box)
        (tmp_path / name).mkdir()
        (tmp_path / name / "results.json").write_text(json.dumps({}))
        audit[f"{name}/probes/herlev_transfer/meanpool"] = [0.74, 0.02]
    (tmp_path / "e8_audit").mkdir()
    (tmp_path / "e8_audit" / "summary.json").write_text(json.dumps(audit))
    out = report(tmp_path, [0, 1, 2])
    row = out["mim"]
    assert row["cric_box"]["window"] == 512
    assert abs(row["cric_box"]["gain"] - 0.029) < 1e-9
    assert row["cric_box"]["spread"] == 0.016  # frozen split sd beats the seed sd here
    assert row["pass"]
    assert "mse" not in out
