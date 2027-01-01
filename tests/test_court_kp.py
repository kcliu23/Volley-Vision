"""Pure-logic checks for training.court_kp: the heatmap splat, the fold split, and the peak
decode - no video/model needed, unlike the actual training run."""
import numpy as np

from training.court_kp.data import gaussian_blob, kfold
from training.court_kp.train import _peaks


def test_gaussian_blob_peaks_at_its_centre():
    blob = gaussian_blob(12.3, 7.8, 24, 16)
    y, x = np.unravel_index(np.argmax(blob), blob.shape)
    assert (x, y) == (12, 8)
    assert gaussian_blob(12.0, 7.0, 24, 16).max() == 1.0


def test_kfold_partitions_every_stem_exactly_once():
    stems = [f"cam{i}" for i in range(23)]
    folds = kfold(stems, 5)
    assert sorted(s for f in folds for s in f) == sorted(stems)
    assert {len(f) for f in folds} <= {4, 5}           # roughly even


def test_peaks_finds_two_separated_bumps_but_merges_close_ones():
    heat = np.zeros((20, 20), np.float32)
    heat += gaussian_blob(3, 3, 20, 20)
    heat = np.maximum(heat, gaussian_blob(16, 16, 20, 20))
    found = _peaks(heat, k=3, min_dist=4, thresh=0.3)
    assert len(found) == 2
    assert {(round(u), round(v)) for u, v, _ in found} == {(3, 3), (16, 16)}

    close = gaussian_blob(3, 3, 20, 20)
    close = np.maximum(close, gaussian_blob(4, 4, 20, 20))       # within min_dist of the first
    found = _peaks(close, k=3, min_dist=4, thresh=0.3)
    assert len(found) == 1
