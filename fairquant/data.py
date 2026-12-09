"""Loading LFW faces and building calibration sets.

The face images come from LFW (Labeled Faces in the Wild). LFW doesn't ship
demographic labels, so a separate script predicts them with a FairFace
classifier and votes per person. That gives us a group label for each image,
which is what the calibration conditions below need.
"""
import json

import numpy as np
import pandas as pd

GROUPS = ["Caucasian", "African", "Asian", "Indian"]


def load_faces(data_dir):
    """Load the aligned face images and their group labels.

    Returns (images, identities, groups) where images is uint8 of shape
    (N, 112, 112, 3) and the other two are string arrays of length N.
    """
    archive = np.load(data_dir / "aligned.npz", allow_pickle=True)
    images = archive["images"]
    identities = archive["identities"]

    labels = pd.read_csv(data_dir / "identity_groups.csv")
    lookup = dict(zip(labels["identity"], labels["rfw_group"]))
    groups = np.array([lookup.get(name, "Unknown") for name in identities])

    return images, identities, groups


def to_model_input(images):
    """Convert uint8 images to what the ONNX model expects.

    ArcFace wants float32, channels-first, scaled to roughly [-1, 1].
    """
    x = (images.astype(np.float32) - 127.5) / 127.5
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def in_batches(array, batch_size):
    for start in range(0, len(array), batch_size):
        yield array[start:start + batch_size]


# The calibration conditions. Each one says what fraction of the calibration
# set should come from each group. These are the experiment's independent
# variable: everything else is held fixed and only this changes.
#
# "skewed" reproduces the ratio used by Neto et al. (BIOSIG 2023), whose
# synthetic calibration data was 365,889 Caucasian to 61,966 African. They
# noticed the imbalance but never tested a balanced version, which is part of
# what motivated this project.
CONDITIONS = {
    "balanced":       {g: 0.25 for g in GROUPS},
    "caucasian_only": {"Caucasian": 1.0},
    "african_only":   {"African": 1.0},
    "asian_only":     {"Asian": 1.0},
    "indian_only":    {"Indian": 1.0},
    "skewed":         {"Caucasian": 365889 / 427855, "African": 61966 / 427855},
    "random":         None,   # ignore groups entirely
}


def build_calibration_set(condition, groups, size, seed, exclude=None):
    """Pick which images to calibrate on.

    Returns indices into the full image array. The size is always exactly
    `size`, whatever the condition - otherwise a condition that happened to
    pick fewer images would be testing set size rather than composition.

    `exclude` holds out the evaluation images so we never calibrate and
    measure on the same faces.
    """
    if condition not in CONDITIONS:
        raise KeyError(f"unknown condition: {condition}")

    rng = np.random.default_rng(seed)

    available = np.arange(len(groups))
    if exclude:
        mask = np.ones(len(groups), dtype=bool)
        mask[list(exclude)] = False
        available = available[mask]
    if len(available) == 0:
        raise ValueError("no images left to calibrate on")

    weights = CONDITIONS[condition]
    if weights is None:
        return np.sort(rng.choice(available, size=size,
                                  replace=len(available) < size))

    available_groups = groups[available]
    present = [g for g in GROUPS if np.any(available_groups == g)]
    wanted = {g: w for g, w in weights.items() if g in present and w > 0}
    if not wanted:
        raise ValueError(
            f"condition '{condition}' needs {sorted(weights)} "
            f"but only {present} are available")

    total_weight = sum(wanted.values())
    picked = []
    for group, weight in wanted.items():
        quota = int(round(size * weight / total_weight))
        if quota == 0:
            continue
        pool = available[available_groups == group]
        # Some groups are small (LFW has only 120 Indian images), so allow
        # sampling with replacement rather than silently returning fewer.
        picked.append(rng.choice(pool, size=quota, replace=len(pool) < quota))

    indices = np.concatenate(picked) if picked else np.array([], dtype=int)

    # Rounding can leave us a couple over or under the target.
    if len(indices) < size:
        pool = available[np.isin(available_groups, list(wanted))]
        extra = rng.choice(pool, size=size - len(indices), replace=True)
        indices = np.concatenate([indices, extra])
    elif len(indices) > size:
        indices = rng.choice(indices, size=size, replace=False)

    return np.sort(indices)


def describe(indices, groups):
    """Count how many images of each group ended up in a set."""
    values, counts = np.unique(groups[indices], return_counts=True)
    return {str(v): int(c) for v, c in zip(values, counts)}


def as_json(mapping):
    return json.dumps(mapping, sort_keys=True)
