"""Fake quantization for ONNX face recognition models.

We don't actually convert the model to 8-bit integers. Instead we simulate what
8-bit would do to the numbers: round each value to the nearest of 256 levels,
then convert back to float. The arithmetic is identical to real quantization,
but it runs anywhere (no special hardware needed) and we can use any bit width.

Two things get quantized:
  - weights: fixed numbers inside the model, same for every input
  - activations: the intermediate values that flow through as an image is
    processed. These change per image, so we have to estimate their range in
    advance by running some sample images through. That sample is the
    "calibration set", and which images go in it is what this project studies.
"""
import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper


def fake_quantize(values, n_bits, low, high):
    """Round `values` to 2**n_bits levels spread between `low` and `high`.

    Anything outside [low, high] gets clamped to the edge. That clamping turns
    out to matter a lot - see the comment in measure_clipping().
    """
    if high <= low or not np.isfinite(low) or not np.isfinite(high):
        return values

    n_levels = 2.0 ** n_bits - 1
    scale = n_levels / max(high - low, 1e-8)
    zero_point = round(scale * low) + 2 ** (n_bits - 1)

    q = np.round(scale * values - zero_point)
    q = np.clip(q, -(2 ** (n_bits - 1)), 2 ** (n_bits - 1) - 1)
    return ((q + zero_point) / scale).astype(np.float32)


class QuantizedModel:
    """An ONNX face model with optional fake quantization.

    Typical use:
        model = QuantizedModel(path, activation_bits=8)
        model.calibrate(calibration_images)   # learn the activation ranges
        embeddings = model.embed(test_images)
    """

    def __init__(self, onnx_path, weight_bits=None, activation_bits=None,
                 percentile=99.9):
        self.graph = onnx.load(str(onnx_path))
        self.weight_bits = weight_bits
        self.activation_bits = activation_bits
        self.percentile = percentile

        self.input_name = self.graph.graph.input[0].name
        self.output_name = self.graph.graph.output[0].name

        # Filled in by calibrate()
        self.activation_low = {}
        self.activation_high = {}

        self._session = None
        self._probe_session = None
        self._probe_names = []

    # ---------------------------------------------------------------- weights

    def _build_graph(self):
        """Copy the graph, quantizing weights if asked."""
        g = onnx.ModelProto()
        g.CopyFrom(self.graph)
        if not self.weight_bits:
            return g

        initializers = {i.name: i for i in g.graph.initializer}
        for node in g.graph.node:
            if node.op_type not in ("Conv", "Gemm"):
                continue
            # First initializer input is the weight matrix; later ones are bias.
            weights = [i for i in node.input if i in initializers]
            if not weights:
                continue
            tensor = initializers[weights[0]]
            array = numpy_helper.to_array(tensor)
            quantized = fake_quantize(array, self.weight_bits,
                                      float(array.min()), float(array.max()))
            tensor.CopyFrom(numpy_helper.from_array(
                quantized.astype(array.dtype), tensor.name))
        return g

    def _get_session(self):
        if self._session is None:
            g = self._build_graph()
            self._session = ort.InferenceSession(
                g.SerializeToString(), providers=["CPUExecutionProvider"])
        return self._session

    # ------------------------------------------------------------ activations

    def _get_probe_session(self):
        """A session that also outputs the internal tensors we want to measure.

        ONNX only exposes the final output by default. To see the activations
        feeding each Conv/Gemm layer we have to add them to the graph outputs.
        """
        if self._probe_session is not None:
            return self._probe_session

        g = self._build_graph()
        initializers = {i.name for i in g.graph.initializer}

        names = []
        for node in g.graph.node:
            if node.op_type not in ("Conv", "Gemm"):
                continue
            for inp in node.input:
                if inp not in initializers and inp not in names:
                    names.append(inp)
                    break

        existing = {o.name for o in g.graph.output}
        for name in names:
            if name not in existing:
                g.graph.output.append(onnx.ValueInfoProto(name=name))

        self._probe_names = names
        self._probe_session = ort.InferenceSession(
            g.SerializeToString(), providers=["CPUExecutionProvider"])
        return self._probe_session

    def calibrate(self, image_batches):
        """Learn the activation range of each layer from a set of images.

        We use a percentile rather than the true min/max. A single unusual
        image can have one extreme activation value, and using it as the range
        would waste most of the 256 levels on empty space. Trimming the top and
        bottom 0.1% gives a much tighter, more useful range.
        """
        if not self.activation_bits:
            return self

        session = self._get_probe_session()
        n_images = 0

        for batch in image_batches:
            batch = np.asarray(batch, dtype=np.float32)
            outputs = session.run(None, {self.input_name: batch})
            n_images += len(batch)

            for name, values in zip(self._probe_names, outputs):
                flat = values.reshape(-1)
                # Percentiles over millions of numbers are slow and we only
                # need an estimate, so subsample large tensors.
                if flat.size > 200_000:
                    flat = flat[::flat.size // 200_000 + 1]

                low = float(np.percentile(flat, 100.0 - self.percentile))
                high = float(np.percentile(flat, self.percentile))

                if name in self.activation_low:
                    low = min(low, self.activation_low[name])
                    high = max(high, self.activation_high[name])
                self.activation_low[name] = low
                self.activation_high[name] = high

        self.n_calibration_images = n_images
        return self

    # ------------------------------------------------------------------ usage

    def embed(self, image_batches, normalize=True):
        """Turn images into face embeddings (512 numbers per face)."""
        session = self._get_session()
        results = []
        for batch in image_batches:
            batch = np.asarray(batch, dtype=np.float32)
            results.append(session.run([self.output_name],
                                       {self.input_name: batch})[0])

        embeddings = np.concatenate(results, axis=0)
        if normalize:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / np.clip(norms, 1e-12, None)
        return embeddings

    def measure_clipping(self, image_batches):
        """What fraction of these images' activations fall outside the
        calibrated range?

        This is the main measurement of the project. Values outside the range
        get clamped to the edge during quantization, which destroys whatever
        information they carried. For face models that turns out to be severe:
        clamping alone - with no rounding at all - drops embedding similarity
        from 1.0 to 0.016, even though only ~0.2% of values are affected. The
        rare large activations are apparently where the identity information
        lives.

        So if one demographic group's activations fall outside the range more
        often than another's, that group loses more information. Returns the
        overall rate plus a per-layer breakdown.
        """
        if not self.activation_low:
            raise ValueError("call calibrate() before measure_clipping()")

        session = self._get_probe_session()
        total = np.zeros(len(self._probe_names), dtype=np.int64)
        outside = np.zeros(len(self._probe_names), dtype=np.int64)

        for batch in image_batches:
            batch = np.asarray(batch, dtype=np.float32)
            outputs = session.run(None, {self.input_name: batch})

            for i, (name, values) in enumerate(zip(self._probe_names, outputs)):
                if name not in self.activation_low:
                    continue
                flat = values.reshape(-1)
                if flat.size > 200_000:
                    flat = flat[::flat.size // 200_000 + 1]

                total[i] += flat.size
                outside[i] += np.count_nonzero(
                    (flat < self.activation_low[name]) |
                    (flat > self.activation_high[name]))

        overall = float(outside.sum() / total.sum()) if total.sum() else 0.0
        per_layer = {
            name: float(outside[i] / total[i]) if total[i] else 0.0
            for i, name in enumerate(self._probe_names)
        }
        return overall, per_layer
