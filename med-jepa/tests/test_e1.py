import numpy as np
import torch

from med_jepa.cells import box
from med_jepa.e1 import DuplicateAwareInfoNCEQueue, E1Config, HiddenCellPredictor, predictor_loss


def test_box_fractions():
    mask = np.zeros((10, 20), bool)
    mask[2:5, 4:10] = True
    assert box(mask) == (0.2, 0.2, 0.5, 0.5)


def test_predictor_shape():
    cfg = E1Config(data_dir=".", output_dir=".", width=32, layers=1, heads=4, grid=4)
    model = HiddenCellPredictor(token_dim=24, target_dim=12, cfg=cfg)
    out = model(torch.randn(3, 16, 24), torch.tensor([[0.1, 0.1, 0.5, 0.6]] * 3))
    assert out.shape == (3, 12)


def test_queue_masks_same_cell_negatives():
    torch.manual_seed(0)
    queue = DuplicateAwareInfoNCEQueue(dim=8, queue_size=16, temperature=0.1)
    targets = torch.randn(4, 8)
    gids = torch.tensor([0, 1, 2, 3])
    queue(targets.clone(), targets, gids)
    assert queue.filled == 4
    # a second batch of the same cells: the queued copies are duplicates, so a perfect
    # prediction keeps a low loss instead of being pushed away from its own earlier targets
    low = queue(targets.clone(), targets, gids)
    unmasked = DuplicateAwareInfoNCEQueue(dim=8, queue_size=16, temperature=0.1)
    unmasked(targets.clone(), targets, torch.tensor([10, 11, 12, 13]))
    high = unmasked(targets.clone(), targets, gids)
    assert low < high


def test_losses_are_zero_or_small_for_perfect_predictions():
    t = torch.randn(6, 5)
    assert predictor_loss("cosine", None, t, t, None) < 1e-6
    assert predictor_loss("mse", None, t, t, None) < 1e-6


def test_readout_label_and_overlap():
    from med_jepa.e1c import label, overlap_f1

    answer = "Clear cytoplasm.\n\nThe most likely cell type is a **Superficial squamous cell**."
    assert label(answer) == "superficial squamous cell"
    assert label("Irregular nucleus. Most consistent with a **atypical squamous cell**.") == (
        "atypical squamous cell"
    )
    assert label("No pick here.") == ""
    assert overlap_f1("a small round nucleus", "a small round nucleus") == 1.0
    assert overlap_f1("cytoplasm", "nucleus") == 0.0
