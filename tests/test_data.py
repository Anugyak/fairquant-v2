"""Tests for calibration set construction.

The important property is that only the composition changes between
conditions. If the size changed too, we couldn't tell which one caused any
effect we measured.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fairquant.data import (build_calibration_set, describe, in_batches,
                            to_model_input)

# A stand-in gallery: plenty of Caucasian faces, fewer of everyone else,
# roughly matching how LFW actually looks.
GROUPS = np.array(["Caucasian"] * 200 + ["African"] * 120 +
                  ["Asian"] * 90 + ["Indian"] * 60)


@pytest.mark.parametrize("condition", [
    "balanced", "caucasian_only", "african_only", "skewed", "random"])
def test_every_condition_gives_the_same_size(condition):
    indices = build_calibration_set(condition, GROUPS, size=64, seed=0)
    assert len(indices) == 64


def test_balanced_is_evenly_split():
    indices = build_calibration_set("balanced", GROUPS, size=120, seed=0)
    counts = describe(indices, GROUPS)
    assert set(counts) == {"Caucasian", "African", "Asian", "Indian"}
    assert max(counts.values()) - min(counts.values()) <= 1


def test_single_group_condition_only_uses_that_group():
    indices = build_calibration_set("african_only", GROUPS, size=64, seed=0)
    assert set(describe(indices, GROUPS)) == {"African"}


def test_skewed_matches_the_prior_work():
    # Neto et al. used 365,889 Caucasian to 61,966 African, about 5.9 to 1.
    indices = build_calibration_set("skewed", GROUPS, size=1000, seed=0)
    counts = describe(indices, GROUPS)
    assert counts["Caucasian"] / counts["African"] == pytest.approx(5.9, rel=0.05)


def test_same_seed_gives_the_same_set():
    a = build_calibration_set("balanced", GROUPS, size=64, seed=3)
    b = build_calibration_set("balanced", GROUPS, size=64, seed=3)
    assert np.array_equal(a, b)


def test_different_seeds_give_different_sets():
    a = build_calibration_set("balanced", GROUPS, size=64, seed=1)
    b = build_calibration_set("balanced", GROUPS, size=64, seed=2)
    assert not np.array_equal(a, b)


def test_excluded_images_are_never_picked():
    held_out = set(range(0, 200))   # every Caucasian image
    indices = build_calibration_set("random", GROUPS, size=50, seed=0,
                                    exclude=held_out)
    assert not (set(indices.tolist()) & held_out)


def test_small_group_still_fills_the_quota():
    # LFW only has 120 Indian images, so asking for more has to work.
    small = np.array(["Indian"] * 5 + ["Caucasian"] * 100)
    indices = build_calibration_set("indian_only", small, size=40, seed=0)
    assert len(indices) == 40
    assert set(describe(indices, small)) == {"Indian"}


def test_unknown_condition_is_rejected():
    with pytest.raises(KeyError):
        build_calibration_set("nonsense", GROUPS, size=10, seed=0)


def test_missing_group_is_rejected():
    only_caucasian = np.array(["Caucasian"] * 50)
    with pytest.raises(ValueError):
        build_calibration_set("african_only", only_caucasian, size=10, seed=0)


def test_image_conversion_shape_and_scale():
    images = np.random.default_rng(0).integers(
        0, 256, (4, 112, 112, 3), dtype=np.uint8)
    converted = to_model_input(images)
    assert converted.shape == (4, 3, 112, 112)
    assert converted.dtype == np.float32
    assert -1.01 <= converted.min() and converted.max() <= 1.01


def test_batching_covers_everything():
    data = np.arange(10)
    batches = list(in_batches(data, 3))
    assert [len(b) for b in batches] == [3, 3, 3, 1]
    assert np.array_equal(np.concatenate(batches), data)
