# fairquant

Does the demographic makeup of a quantization calibration set decide which
group a compressed face recognition model works worst for?

I expected yes. The answer is no, and the gap doesn't move at all.

## Background

Face recognition models are big. To run one on a phone you usually quantize
it: store the numbers as 8-bit integers instead of 32-bit floats, and the
model shrinks to about a quarter of its size.

Part of that process needs a calibration set. The model has to know roughly
what range of values to expect at each layer, so you push a few hundred sample
images through and record the minimum and maximum. Anything outside that range
later gets clamped to the edge.

Almost nobody reports which images they used for this step. It's treated as a
technical detail. But if the calibration images are mostly one demographic
group, the recorded ranges fit that group's faces, and other groups' values
might get clamped more often. That was the hypothesis.

## What prompted it

The closest existing work is *Compressed Models Decompress Race Biases* (Neto
et al., BIOSIG 2023). They found that calibrating with synthetic faces gives a
less racially biased model than calibrating with real ones, which is odd.
Their explanation:

> "It might be possible that introducing variability and unseen data for the
> quantization increases the capability of the model to be robust for all
> ethnicities."

So they don't know either. And reading their setup closely, their synthetic
calibration data was itself lopsided: 365,889 Caucasian images against 61,966
African, roughly 6 to 1. They mention the imbalance and never test a balanced
version.

The obvious follow-up is to vary the calibration makeup on purpose and watch
what happens. The `skewed` condition here reproduces their 6:1 ratio so it can
be compared against a balanced one.

## Method

Instead of measuring accuracy at the end, I measure the mechanism in the
middle: how often each group's activations fall outside the calibrated range.
Values outside get clamped, and clamping loses information.

Clamping hurts far more than I expected. Clamping activations to the
calibrated range, with no rounding at all, drops embedding similarity from 1.0
to 0.016, even though only about 0.2% of values are affected. The identity
information apparently sits in the rare large activations.

That makes the clipping rate a sensitive readout, and a cheap one: a single
forward pass per group, no quantized inference needed.

Six calibration conditions (balanced, Caucasian only, African only, Asian
only, the 6:1 skew, random), three random seeds, three models.

## Results

African faces are clipped most under every single condition, on every model,
including when the calibration set is 100% African faces. That's 18 out of 18
model-by-condition cells. Caucasian faces are clipped least in 14 of the 18;
Indian takes the bottom spot in the other four, all on MobileFaceNet and all
by margins smaller than the seed noise.

On ArcFace the full ordering is African > Asian > Indian > Caucasian under all
six conditions. On the other two models the bottom two places sometimes swap.
African first and Asian second never move.

The disparity ratio sits at 1.19 with a standard deviation of 0.004, across
conditions as different as "all Caucasian" and "all African".

| condition | Caucasian | African | Asian | Indian |
|---|---|---|---|---|
| african_only | 0.1349 | 0.1599 | 0.1426 | 0.1419 |
| asian_only | 0.1516 | 0.1805 | 0.1597 | 0.1591 |
| balanced | 0.1497 | 0.1780 | 0.1581 | 0.1578 |
| caucasian_only | 0.1557 | 0.1861 | 0.1655 | 0.1651 |
| random | 0.1543 | 0.1843 | 0.1638 | 0.1631 |
| skewed | 0.1552 | 0.1851 | 0.1645 | 0.1643 |

(clipping rate, %, averaged over three seeds)

The rows shift up and down together but the pattern across the columns never
changes. Calibrating on African faces lowers the rate for everyone (African
faces have wider-tailed activations, so they produce a wider range), but it
doesn't change who comes last.

### It holds across models

| model | training data | African penalty | ratio |
|---|---|---|---|
| ArcFace R50 | WebFace600K | +19.1% | 1.19 |
| MobileFaceNet | WebFace600K | +9.1% | 1.10 |
| Glint R100 | Glint360K | +12.2% | 1.12 |

Three architectures, two training sets, a 19x range in model size. The
direction is the same every time; only the size of the gap changes. Changing
the model moves the disparity. Changing the calibration set doesn't.

## What this means

Rebalancing the calibration set does not fix compression bias. Giving each
group its own calibration range doesn't either. I tried that too, and it made
the ratio slightly worse, because it takes away the majority group's advantage
rather than helping the minority group.

The disparity lives in the model's learned representation, not in the
quantization procedure. Whoever wants to fix it has to work on the
architecture or the training data.

This also suggests an explanation for the synthetic-data result above. If
synthetic faces simply have wider activation ranges, they clip less for
everyone, which shows up as reduced bias in an aggregate metric. That fits
their finding without the calibration set needing to be demographically
balanced. Theirs wasn't.

## Running it

```bash
pip install -r requirements.txt
python -m pytest tests/ -q
```

39 tests. The ones needing the 174 MB ArcFace checkpoint skip themselves if
it isn't downloaded.

The experiment needs `data/aligned.npz` and `data/identity_groups.csv`:
aligned LFW face crops plus a demographic label per identity. Neither is
included here (together they're about 650 MB, and LFW has its own terms).

```bash
python scripts/run_experiment.py --tag arcface_r50
python scripts/analyse.py
```

About 20 minutes per model on a laptop CPU. Results land in `outputs/`.

For the other two models:

```bash
python scripts/run_experiment.py --tag mobilefacenet \
    --model ~/.insightface/models/buffalo_s/w600k_mbf.onnx
python scripts/run_experiment.py --tag glint_r100 \
    --model ~/.insightface/models/antelopev2/antelopev2/glintr100.onnx
```

## Files

```
fairquant/
  quantization.py   fake quantization, calibration, clipping measurement
  data.py           loading faces, building calibration sets
scripts/
  run_experiment.py the experiment
  analyse.py        reads the CSVs and answers the question
tests/              39 tests
outputs/            result CSVs
```

## Caveats

The demographic labels are predicted by a classifier, not self-reported. They
record what a model infers from a photo, nothing more. The four categories
come from the RFW benchmark so results stay comparable to prior work. Race
isn't a property you can read off a face; the taxonomy is imposed.

LFW is mostly Caucasian. There are only 120 Indian images in the whole
dataset, so every Indian number here is shaky.

Clipping rate shows where information is lost. It is not a verification error
rate, and connecting the two is the obvious next step.

Everything is measured on one benchmark. RFW would be the right second
dataset but needs emailed approval from its maintainers.

## Data and models

- LFW images: `logasja/lfw` on HuggingFace
- Face models: insightface `buffalo_l`, `buffalo_s`, `antelopev2`
- Demographic labels: a FairFace-trained classifier, majority vote per person

All downloaded from their original sources under their own terms. No images or
weights are included in this repository.
