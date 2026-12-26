from pathlib import Path

import numpy as np

from med_jepa.e3 import CANVAS, CX22_CELL, LabelledCell, box_pool, metrics, split, window


def cell(centre, box, path=Path("x")):
    return LabelledCell("s", path, centre, box, "a", False, False)


def test_window_box_fractions_and_pseudo_box():
    image = np.zeros((1000, 1000, 3), np.uint8)
    out, frac = window(image, cell((500, 500), (450, 400, 550, 600)), 400)
    assert out.shape == (CANVAS, CANVAS, 3)
    assert np.allclose(frac, (0.375, 0.25, 0.625, 0.75))
    _, frac = window(image, cell((500, 500), None), 400)
    half = CX22_CELL / CANVAS / 2
    assert np.allclose(frac, (0.5 - half, 0.5 - half, 0.5 + half, 0.5 + half))
    # near the edge the window shifts inside the slide and the box follows the cell
    _, frac = window(image, cell((50, 500), (0, 450, 100, 550)), 400)
    assert np.allclose(frac, (0.0, 0.375, 0.25, 0.625))


def test_single_crop_sits_at_cx22_scale_on_plain_background():
    image = np.full((80, 160, 3), 200, np.uint8)
    image[20:60, 40:120] = 50
    out, frac = window(image, cell((80, 40), (0, 0, 160, 80)), None)
    assert abs((frac[2] - frac[0]) * CANVAS - CX22_CELL) < 1
    assert (out[0, 0] == 200).all()


def test_box_pool_mean_of_inside_tokens():
    tokens = np.arange(16, dtype=np.float32).reshape(1, 16, 1)  # 4 x 4 grid
    pooled = box_pool(tokens, np.array([[0.0, 0.0, 0.5, 0.5]]), 4)
    assert pooled[0, 0] == np.mean([0, 1, 4, 5])


def test_split_by_slide_and_metrics():
    slides = [f"s{i // 3}" for i in range(300)]
    sides = split(slides, 0)
    for s in set(slides):
        assert len({sides[i] for i in range(300) if slides[i] == s}) == 1
    assert set(sides) == {0, 1, 2}
    y = np.array([0, 0, 0, 1])
    assert metrics(y, np.zeros(4, int), 2)["balanced_acc"] == 0.5
    assert metrics(y, y, 2)["macro_f1"] == 1.0
