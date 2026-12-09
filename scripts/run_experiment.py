#!/usr/bin/env python
"""Main experiment.

Question: when you quantize a face recognition model, does the demographic
makeup of the calibration set decide which group the model works worst for?

Method: for each calibration condition (balanced, Caucasian-only,
African-only, ...), calibrate the model on that set, then measure how often
each group's activations fall outside the calibrated range. Values outside
get clipped, and clipping destroys information, so a higher rate means that
group loses more.

If the hypothesis is right, calibrating on group X should give group X the
lowest clipping rate. Run it and see.

Usage:
    python scripts/run_experiment.py
    python scripts/run_experiment.py --model ~/.insightface/models/buffalo_s/w600k_mbf.onnx --tag mobilefacenet
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fairquant.data import (GROUPS, as_json, build_calibration_set, describe,
                            in_batches, load_faces, to_model_input)
from fairquant.quantization import QuantizedModel

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = Path.home() / ".insightface/models/buffalo_l/w600k_r50.onnx"


def pick_eval_images(groups, per_group, seed=12345):
    """Hold out some images from each group to measure on.

    These are kept out of every calibration set so we never test on the same
    faces we calibrated with.
    """
    rng = np.random.default_rng(seed)
    chosen = {}
    for group in GROUPS:
        pool = np.flatnonzero(groups == group)
        if len(pool) == 0:
            print(f"  no images for {group}, skipping it")
            continue
        n = min(per_group, len(pool))
        chosen[group] = rng.choice(pool, size=n, replace=False)
        print(f"  {group}: {n} evaluation images")
    return chosen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--tag", default=None,
                        help="name for this model in the output file")
    parser.add_argument("--conditions", nargs="+",
                        default=["balanced", "caucasian_only", "african_only",
                                 "asian_only", "skewed", "random"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--calibration-size", type=int, default=512)
    parser.add_argument("--eval-per-group", type=int, default=256)
    parser.add_argument("--bits", type=int, default=8)
    parser.add_argument("--percentile", type=float, default=99.9)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    tag = args.tag or Path(args.model).stem
    out_file = ROOT / "outputs" / f"clipping_{tag}.csv"
    out_file.parent.mkdir(exist_ok=True)
    started = time.time()

    print(f"model: {tag}")
    images, identities, groups = load_faces(ROOT / "data")
    print(f"loaded {len(images)} images")
    print(dict(pd.Series(groups).value_counts()))

    print("\nholding out evaluation images:")
    eval_images = pick_eval_images(groups, args.eval_per_group)
    held_out = {int(i) for idx in eval_images.values() for i in idx}

    # Pre-convert the evaluation images once instead of per condition.
    eval_inputs = {g: to_model_input(images[idx])
                   for g, idx in eval_images.items()}

    rows = []
    total_runs = len(args.conditions) * len(args.seeds)
    run = 0

    print(f"\nrunning {total_runs} calibrations\n")
    for condition in args.conditions:
        for seed in args.seeds:
            run += 1
            calib_idx = build_calibration_set(
                condition, groups, args.calibration_size, seed,
                exclude=held_out)

            model = QuantizedModel(args.model, activation_bits=args.bits,
                                   percentile=args.percentile)
            model.calibrate(in_batches(
                to_model_input(images[calib_idx]), args.batch_size))

            rates = {}
            for group, inputs in eval_inputs.items():
                overall, _ = model.measure_clipping(
                    in_batches(inputs, args.batch_size))
                rates[group] = overall

            values = list(rates.values())
            worst = max(rates, key=rates.get)
            best = min(rates, key=rates.get)
            ratio = max(values) / min(values) if min(values) > 0 else float("nan")

            row = {"model": tag, "condition": condition, "seed": seed,
                   "calibration_size": len(calib_idx),
                   "calibration_makeup": as_json(describe(calib_idx, groups)),
                   "worst_group": worst, "best_group": best,
                   "ratio": ratio}
            row.update({f"clip_{g}": r for g, r in rates.items()})
            rows.append(row)

            summary = "  ".join(f"{g[:4]}={r * 100:.3f}%"
                                for g, r in rates.items())
            print(f"[{run}/{total_runs}] {condition:15s} seed {seed}  "
                  f"{summary}   worst={worst}  ratio={ratio:.2f}")

            pd.DataFrame(rows).to_csv(out_file, index=False)

    print(f"\nwrote {out_file}  ({time.time() - started:.0f}s)")
    print("\nNow run: python scripts/analyse.py")


if __name__ == "__main__":
    main()
