"""Tests that run the real ArcFace model.

These need the 174 MB checkpoint, so they skip themselves if it isn't
downloaded yet.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fairquant.quantization import QuantizedModel

MODEL = Path.home() / ".insightface/models/buffalo_l/w600k_r50.onnx"
pytestmark = pytest.mark.skipif(not MODEL.exists(),
                                reason="ArcFace model not downloaded")


def fake_faces(n=4, seed=0):
    rng = np.random.default_rng(seed)
    images = rng.integers(0, 256, (n, 112, 112, 3)).astype(np.float32)
    return np.ascontiguousarray(((images - 127.5) / 127.5).transpose(0, 3, 1, 2))


@pytest.fixture(scope="module")
def plain_model():
    return QuantizedModel(MODEL)


def test_embeddings_have_the_right_shape(plain_model):
    embeddings = plain_model.embed([fake_faces()])
    assert embeddings.shape == (4, 512)
    assert np.isfinite(embeddings).all()


def test_embeddings_are_normalised(plain_model):
    embeddings = plain_model.embed([fake_faces()])
    assert np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-5)


def test_same_input_gives_same_output(plain_model):
    images = fake_faces()
    assert np.allclose(plain_model.embed([images]),
                       plain_model.embed([images]), atol=1e-6)


def test_different_faces_give_different_embeddings(plain_model):
    a = plain_model.embed([fake_faces(seed=1)])
    b = plain_model.embed([fake_faces(seed=2)])
    assert not np.allclose(a, b)


def test_eight_bit_weights_barely_change_the_output(plain_model):
    images = fake_faces()
    reference = plain_model.embed([images])

    quantized = QuantizedModel(MODEL, weight_bits=8)
    similarity = float(np.mean(np.sum(reference * quantized.embed([images]),
                                      axis=1)))
    assert similarity > 0.95


def test_fewer_weight_bits_hurts_more(plain_model):
    images = fake_faces()
    reference = plain_model.embed([images])

    similarities = {}
    for bits in (8, 6, 4):
        model = QuantizedModel(MODEL, weight_bits=bits)
        similarities[bits] = float(np.mean(
            np.sum(reference * model.embed([images]), axis=1)))

    assert similarities[8] > similarities[6] > similarities[4]


def test_calibration_records_a_range_for_every_layer():
    model = QuantizedModel(MODEL, activation_bits=8)
    model.calibrate([fake_faces(8)])
    assert len(model.activation_low) > 40
    assert model.n_calibration_images == 8
    for name in model.activation_low:
        assert model.activation_low[name] < model.activation_high[name]


def test_clipping_needs_calibration_first():
    model = QuantizedModel(MODEL, activation_bits=8)
    with pytest.raises(ValueError):
        model.measure_clipping([fake_faces()])


def test_clipping_rate_is_small_but_not_zero():
    model = QuantizedModel(MODEL, activation_bits=8, percentile=99.9)
    model.calibrate([fake_faces(16, seed=1)])

    overall, per_layer = model.measure_clipping([fake_faces(8, seed=2)])
    # Trimming at the 99.9th percentile should leave roughly 0.2% outside.
    assert 0.0 < overall < 0.05
    assert len(per_layer) == len(model.activation_low)


def test_a_narrower_percentile_clips_more():
    images = fake_faces(8, seed=3)
    calibration = [fake_faces(16, seed=4)]

    loose = QuantizedModel(MODEL, activation_bits=8, percentile=99.99)
    loose.calibrate(calibration)
    tight = QuantizedModel(MODEL, activation_bits=8, percentile=99.0)
    tight.calibrate(calibration)

    assert tight.measure_clipping([images])[0] > loose.measure_clipping([images])[0]


def test_different_calibration_sets_give_different_ranges():
    # If this failed, the whole experiment would be measuring nothing.
    narrow = QuantizedModel(MODEL, activation_bits=8)
    narrow.calibrate([fake_faces(8, seed=5) * 0.2])

    wide = QuantizedModel(MODEL, activation_bits=8)
    wide.calibrate([fake_faces(8, seed=6) * 3.0])

    assert narrow.activation_high != wide.activation_high
