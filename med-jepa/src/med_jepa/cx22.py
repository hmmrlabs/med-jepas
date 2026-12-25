"""Cells from Cx22 (Liu et al., Computers in Biology and Medicine 2022): full (amodal) cytoplasm
labels for 512 x 512 crops of real overlapping cervical cells. The labels ship without images;
each crop is rebuilt from a CCEDD source slide (2048 x 1536 RGB) with the ROI the label files
record, following Cx22's `ImageDataGenerator.m`: crop, shrink to fit 512 when either side is at
least 512, and paste at the top left of a white canvas.

The label files are MATLAB v7.3 (HDF5). MATLAB stores arrays column-major, so masks read with
h5py are transposed. `ImageDataNames` is a MATLAB string array, kept in the file's `#refs#/c`
block as: version, number of dimensions, the dimensions, each string's length, then UTF-16
characters packed into the remaining 64-bit words.
"""

from pathlib import Path

import h5py
import numpy as np
from PIL import Image
from scipy import ndimage

from med_jepa.cells import Cell

SPLITS = ("Cx22-Multi-Train", "Cx22-Multi-Test", "Cx22-Pair")
SIZE = 512


def string_array(path: Path) -> list[str]:
    words = h5py.File(path)["#refs#/c"][()].ravel()
    ndims = int(words[1])
    count = int(np.prod(words[2 : 2 + ndims]))
    lengths = [int(n) for n in words[2 + ndims : 2 + ndims + count]]
    chars = np.frombuffer(words[2 + ndims + count :].tobytes(), "<u2")[: sum(lengths)]
    text = chars.tobytes().decode("utf-16-le")
    out, start = [], 0
    for length in lengths:
        out.append(text[start : start + length])
        start += length
    return out


def rebuild(slide: np.ndarray, x: int, y: int, w: int, h: int) -> tuple[np.ndarray, tuple]:
    """The 512 x 512 crop, and the (rows, cols) of the canvas the slide region covers."""
    region = slide[y : y + h, x : x + w]
    rows, cols = region.shape[:2]
    if h >= SIZE or w >= SIZE:
        if h >= w:
            rows, cols = SIZE, round(SIZE / h * cols)
        else:
            rows, cols = round(SIZE / w * rows), SIZE
        region = np.array(Image.fromarray(region).resize((cols, rows), Image.Resampling.BILINEAR))
    canvas = np.full((SIZE, SIZE, 3), 255, np.uint8)
    canvas[:rows, :cols] = region
    return canvas, (rows, cols)


def instance_masks(path: Path, index: int) -> list[np.ndarray]:
    labels = h5py.File(path)
    refs = labels["cyto_ins"][0, index]
    return [labels[r][()].T > 0 for r in labels[refs][()].ravel()]


def load_images(root: Path, split: str):
    """Yield (slide name, canvas, covered (rows, cols), cytoplasm masks) for every crop."""
    folder = root / split
    names = string_array(folder / "generator/ImageDataNames.mat")
    xy = h5py.File(folder / "generator/ROIs_x_y.mat")["ROIs_x_y"][()]
    wh = h5py.File(folder / "generator/ROIs_W_H.mat")["ROIs_W_H"][()]
    for i, name in enumerate(names):
        slide = np.array(Image.open(root / "CCEDD/png_src/png" / f"{name}.png").convert("RGB"))
        canvas, covered = rebuild(slide, int(xy[0, i]), int(xy[1, i]), int(wh[0, i]), int(wh[1, i]))
        yield name, canvas, covered, instance_masks(folder / "cyto/cyto_ins.mat", i)


def load_pool(root: Path, splits=SPLITS[:2]) -> tuple[list[Cell], np.ndarray]:
    """Free-lying cells (touching no other labelled cell and not cut by the crop's edge), keyed
    by source slide so a split never puts one slide on both sides, and background RGB pixels."""
    cells: list[Cell] = []
    background: list[np.ndarray] = []
    for split in splits:
        for n, (name, canvas, (rows, cols), masks) in enumerate(load_images(root, split)):
            inside = np.zeros((SIZE, SIZE), bool)
            inside[1 : rows - 1, 1 : cols - 1] = True
            union = np.logical_or.reduce(masks) if masks else np.zeros_like(inside)
            # keep background a few pixels away from any cell edge
            far = ~ndimage.binary_dilation(union, iterations=4) & inside
            background.append(canvas[far][::7])
            for k, mask in enumerate(masks):
                others = union & ~mask if len(masks) > 1 else np.zeros_like(mask)
                if (mask & others).any() or (mask & ~inside).any() or mask.sum() < 200:
                    continue
                rs, cs = ndimage.find_objects(mask.astype(np.uint8))[0]
                cells.append(
                    Cell(
                        pixels=np.where(mask[..., None], canvas, 0)[rs, cs].astype(np.uint8),
                        mask=mask[rs, cs].copy(),
                        source=f"{split}/{n}/{k}",
                        image=f"slide/{name}",
                    )
                )
    return cells, np.concatenate(background)
