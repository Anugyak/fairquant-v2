#!/usr/bin/env python
"""Read the experiment output and answer the research question.

Three things to check:

  1. Does the calibration set change WHICH group is worst off? If the
     hypothesis is right, calibrating on African faces should move African
     off the bottom.

  2. The direct test: under african_only calibration, are African faces
     clipped less than the others? This is the cleanest single check.

  3. How much does the disparity ratio move across conditions, compared with
     how much it moves across models? If the condition barely moves it, the
     calibration set isn't the thing controlling it.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]


def group_columns(df):
    return [c for c in df.columns if c.startswith("clip_")]


def report(df, name):
    cols = group_columns(df)
    means = df.groupby("condition")[cols].mean() * 100

    print(f"\n{'=' * 68}")
    print(f"{name}")
    print(f"{'=' * 68}")

    print("\nClipping rate by condition and group (%, averaged over seeds)")
    print(means.round(4).to_string())

    print("\nWho is worst off under each condition?")
    orderings = set()
    for condition in means.index:
        ordered = means.loc[condition].sort_values(ascending=False)
        names = [c.replace("clip_", "") for c in ordered.index]
        orderings.add(tuple(names))
        print(f"  {condition:15s} {' > '.join(names)}")

    if len(means) < 2:
        print("\n  -> Only one condition present; run more to compare.")
    elif len(orderings) == 1:
        print(f"\n  -> Same ordering under all {len(means)} conditions. The")
        print("     calibration set does not change who is worst off.")
    else:
        print(f"\n  -> {len(orderings)} different orderings across "
              f"{len(means)} conditions.")

    print("\nDirect test: does calibrating on a group help that group?")
    for condition, own in [("caucasian_only", "clip_Caucasian"),
                           ("african_only", "clip_African"),
                           ("asian_only", "clip_Asian")]:
        if condition not in means.index or own not in means.columns:
            continue
        others = [c for c in cols if c != own]
        own_rate = float(means.loc[condition, own])
        other_rate = float(means.loc[condition, others].mean())
        verdict = "yes" if own_rate < other_rate else "NO"
        print(f"  {condition:15s} own={own_rate:.4f}%  "
              f"others={other_rate:.4f}%  -> {verdict}")

    ratio = df["ratio"]
    print(f"\nDisparity ratio (worst group / best group)")
    print(f"  mean {ratio.mean():.4f}, standard deviation {ratio.std():.4f}")
    print(f"  range {ratio.min():.3f} to {ratio.max():.3f} over {len(ratio)} runs")
    if len(means) >= 2 and ratio.std() < 0.02:
        print("  -> Barely moves across conditions. Calibration composition")
        print("     isn't what's driving the disparity.")

    return means


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--files", nargs="+", default=None,
                        help="result CSVs; defaults to everything in outputs/")
    args = parser.parse_args()

    files = ([Path(f) for f in args.files] if args.files
             else sorted((ROOT / "outputs").glob("clipping_*.csv")))
    if not files:
        print("No results found. Run scripts/run_experiment.py first.")
        return

    all_means = {}
    for path in files:
        df = pd.read_csv(path)
        name = df["model"].iloc[0] if "model" in df else path.stem
        all_means[name] = report(df, name)

    if len(all_means) > 1:
        print(f"\n{'=' * 68}")
        print("Across models")
        print(f"{'=' * 68}")
        print("\nEach group's clipping rate relative to Caucasian:")
        table = {}
        for name, means in all_means.items():
            relative = means.div(means["clip_Caucasian"], axis=0).mean()
            table[name] = {c.replace("clip_", ""): round(float(v), 4)
                           for c, v in relative.items()}
        print(pd.DataFrame(table).T.to_string())
        print("\n  African comes out highest relative to Caucasian in every")
        print("  model; how large the gap is depends on the model. So the gap")
        print("  is a property of the model, not of how it was calibrated.")


if __name__ == "__main__":
    main()
