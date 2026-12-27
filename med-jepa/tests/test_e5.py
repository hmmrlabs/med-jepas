import numpy as np
import torch

from med_jepa.slide_jepa import barlow
from med_jepa.surprise import box_indices


def test_barlow_is_zero_for_decorrelated_match():
    torch.manual_seed(0)
    x = torch.randn(4096, 8)
    q, _ = torch.linalg.qr(torch.randn(4096, 8))  # orthonormal columns: uncorrelated dims
    q = q * 64
    assert barlow(q, q, 0.005).item() < 1e-3
    assert barlow(x, -x, 0.005).item() > 3.9  # anti-correlated: (1 - (-1))^2 per dimension


def test_barlow_scale_free():
    torch.manual_seed(0)
    p, t = torch.randn(512, 16), torch.randn(512, 16)
    assert abs(barlow(p, t, 0.005).item() - barlow(10 * p + 3, t, 0.005).item()) < 1e-4


def test_box_indices_cover_box_and_never_empty():
    idx = box_indices((0.0, 0.0, 0.25, 0.5), 8)
    rows, cols = np.divmod(idx, 8)
    assert set(rows) == {0, 1, 2, 3} and set(cols) == {0, 1}
    assert len(box_indices((0.5, 0.5, 0.51, 0.51), 8)) == 1
