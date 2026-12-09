"""Tests for the fake quantization maths."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fairquant.quantization import fake_quantize


def test_more_bits_means_less_error():
    values = np.random.default_rng(0).normal(0, 0.05, 5000).astype(np.float32)
    low, high = float(values.min()), float(values.max())

    errors = []
    for bits in (8, 6, 4):
        rounded = fake_quantize(values, bits, low, high)
        errors.append(np.abs(rounded - values).mean())

    assert errors[0] < errors[1] < errors[2]


@pytest.mark.parametrize("bits,max_levels", [(8, 256), (6, 64), (4, 16)])
def test_number_of_levels_matches_bit_width(bits, max_levels):
    values = np.random.default_rng(1).normal(0, 0.1, 5000).astype(np.float32)
    rounded = fake_quantize(values, bits, float(values.min()), float(values.max()))
    assert 2 <= len(np.unique(rounded)) <= max_levels


def test_eight_bit_is_nearly_lossless():
    values = np.random.default_rng(2).normal(0, 0.05, 5000).astype(np.float32)
    rounded = fake_quantize(values, 8, float(values.min()), float(values.max()))
    relative_error = np.linalg.norm(rounded - values) / np.linalg.norm(values)
    assert relative_error < 0.02


def test_values_do_not_collapse_to_one_number():
    # An early version of this had a sign error in the zero point that mapped
    # every input to the same output. The symptom was that different bit
    # widths all gave identical results, so this guards against that.
    values = np.random.default_rng(3).normal(0, 0.05, 1000).astype(np.float32)
    rounded = fake_quantize(values, 8, float(values.min()), float(values.max()))
    assert len(np.unique(rounded)) > 50
    assert rounded.std() > 0.5 * values.std()


def test_output_stays_inside_the_range():
    values = np.random.default_rng(4).normal(0, 0.05, 2000).astype(np.float32)
    low, high = float(values.min()), float(values.max())
    rounded = fake_quantize(values, 6, low, high)
    margin = (high - low) * 0.05
    assert rounded.min() >= low - margin
    assert rounded.max() <= high + margin


def test_values_outside_the_range_get_clamped():
    # This is the behaviour the whole project rests on.
    values = np.array([-5.0, 0.0, 5.0], dtype=np.float32)
    rounded = fake_quantize(values, 8, -1.0, 1.0)
    assert rounded[0] > -1.5   # pulled up toward the low edge
    assert rounded[2] < 1.5    # pulled down toward the high edge


def test_flat_range_is_left_alone():
    values = np.full(10, 0.3, dtype=np.float32)
    assert np.allclose(fake_quantize(values, 8, 0.3, 0.3), values)


def test_bad_range_is_left_alone():
    values = np.array([1.0, 2.0], dtype=np.float32)
    assert np.allclose(fake_quantize(values, 8, np.nan, 1.0), values)
    assert np.allclose(fake_quantize(values, 8, 5.0, 1.0), values)


def test_wider_range_is_coarser_near_zero():
    # Same bit budget spread over a wider span means bigger steps, which is
    # why the calibration range matters at all.
    values = np.random.default_rng(5).normal(0, 1.0, 1000).astype(np.float32)
    tight = fake_quantize(values, 6, -1.0, 1.0)
    wide = fake_quantize(values, 6, -4.0, 4.0)

    middle = np.abs(values) < 0.5
    assert np.abs(wide - values)[middle].mean() > np.abs(tight - values)[middle].mean()


def test_matches_the_reference_implementation():
    """Check our maths against QuantFace, the method the prior work used.

    Skipped if the original repo isn't checked out next to this one.
    """
    reference_file = (Path(__file__).resolve().parents[2] / "fairquant" / "src"
                      / "fairquant" / "quantization_utils" / "quant_utils.py")
    if not reference_file.exists():
        pytest.skip("QuantFace reference not available")

    torch = pytest.importorskip("torch")

    # Load the file directly: both projects use the package name "fairquant",
    # so a normal import would pick up the wrong one.
    import importlib.util
    spec = importlib.util.spec_from_file_location("quantface_ref", reference_file)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    AsymmetricQuantFunction = reference.AsymmetricQuantFunction

    values = np.random.default_rng(0).normal(0, 0.05, (32, 16, 3, 3)).astype(np.float32)
    low, high = float(values.min()), float(values.max())

    for bits in (8, 6, 4):
        ours = fake_quantize(values, bits, low, high)
        theirs = AsymmetricQuantFunction.apply(
            torch.from_numpy(values), bits,
            torch.tensor(low), torch.tensor(high)).numpy()
        assert np.abs(ours - theirs).max() < 1e-6, f"mismatch at {bits} bits"
