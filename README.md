## Source code associated with the paper

# **Lightweight Convolutional Backbones for Imbalance-Aware Classification of Radio Access Technologies in Spectrograms**

*Extended version of the SBrT 2026 paper "Imbalance-Aware MobileNet for Automated Classification of Radio Technologies in Spectrograms", prepared for submission to the Journal of Communication and Information Systems (JCIS).*

Developed mainly by **Prof. Eliezer Soares Flores** (https://scholar.google.com.br/citations?user=3jNjADcAAAAJ&hl=pt-BR&oi=ao).

If you are interested in this work, would like to discuss possible collaborations, or encounter any difficulties reproducing the experiments, please feel free to contact me at:

**eliezersflores@gmail.com**

## 1. What this repository adds to the conference version

The conference version
(https://github.com/eliezersflores/imbalance-aware-rat-spectrogram-classification)
evaluated a single feature extractor, MobileNetV3-Small, under two training
configurations. This repository keeps that pipeline unchanged and extends the
evaluation along three directions:

1. **Eight backbones instead of one.** Six lightweight, edge-oriented
   architectures (MobileNetV3-Small, MobileNetV3-Large, MobileNetV2,
   NASNet-Mobile, EfficientNet-B0, EfficientNetV2-B0) and two substantially
   heavier reference models (ResNet-50, ConvNeXt-Tiny) that bound how much
   accuracy is given up by staying in the lightweight regime.

2. **Three imbalance-aware regimes instead of two.** Besides the plain
   baseline and the full treatment of the conference paper, an intermediate
   configuration applying only inverse-frequency class weights is included.
   This separates the contribution of equalizing the classes from the
   contribution of equalizing the recordings inside each class.

3. **Measured computational cost.** Parameter counts, multiply-accumulate
   operations, serialized model size and measured GPU and CPU inference
   latency. The conference version claimed computational efficiency without
   measuring it.

Everything that has to be identical across backbones — the recording-level
split, the classification head, the augmentation, the optimizer and the
schedule — is defined once in `common.py` and shared, so differences in the
results are attributable to the feature extractor and to the weighting regime
rather than to the experimental setup.

## 2. Environment setup

```bash
pip install -r requirements.txt
```

The experiments reported in the paper were run with TensorFlow 2.21 and Keras
3.12 on an NVIDIA RTX 4090.

## 3. Dataset

This work uses the **ElectroSense PSD Spectrum Dataset**, a publicly available
dataset of real-world spectrum measurements collected via RTL-SDR sensors over
the 24 MHz to 1.7 GHz range, covering six radio access technologies: DAB,
DVB-T, FM, GSM, LTE and TETRA.

The spectrogram crops consumed here are the output of the preprocessing stage
of the conference-version repository, which partitions each variable-width
spectrogram into 215-column segments and resizes them to 224x224. Rather than
duplicating roughly 3,400 images, this repository expects the `images/`
directory of that repository:

```bash
ln -s ../imbalance-aware-rat-spectrogram-classification/images images
```

The expected layout is:

```text
images/
├── trainval/{dab,dvbt,fm,gsm,lte,tetra}/<recording>_k<NN>.png
└── test/{dab,dvbt,fm,gsm,lte,tetra}/<recording>_k<NN>.png
```

To regenerate the crops from scratch, download the dataset from Zenodo
(https://zenodo.org/records/7521246), place the
`spectrum_bands/opt/shared/alessio/Data_Transmitters_Identification/spectrum_bands_2`
folder at the root of the conference-version repository, and run its
`build_metadata.py`, `split_dataset.py`, `build_images_trainval.py` and
`build_images_test.py` scripts, in that order.

## 4. Experimental design

The partition is performed at the **recording level**: every crop extracted
from a given `.npy` spectrum matrix stays in a single subset. A crop-level
split leaks, and inflates validation accuracy by roughly 15 points. The
training/validation split is driven by a fixed seed, so all backbones see
exactly the same recordings and the comparison is paired.

The three weighting regimes, selected with `--weighting`, are:

| Regime | Flag value | Treatment |
| --- | --- | --- |
| Baseline | `none` | Imbalance-agnostic |
| Class weights | `class` | Inverse-frequency class weights |
| Proposed | `class+rec` | Class weights, plus recording weights inside each class, plus a cap of 60 training crops per recording |

The second level matters because this dataset is imbalanced across recordings
as much as across classes: a single DAB recording alone provides about 76% of
the crops of its class, so a class-weighted model still ends up memorizing that
one recording instead of learning the technology.

## 5. Execution order

Run the whole benchmark, which trains and evaluates every backbone under every
regime, sequentially and each in its own subprocess:

```bash
python run_benchmark.py
```

Individual configurations can be run directly:

```bash
python train.py --backbone mobilenetv3_small --weighting class+rec
python test.py  --backbone mobilenetv3_small --weighting class+rec
```

Measure the computational cost of every backbone. Run this on an otherwise
idle GPU, since it reports measured latency:

```bash
python profile_backbones.py
```

Finally, generate the tables and figures of the paper:

```bash
python make_tables.py
```

## 6. Outputs

```text
results/
├── trainval/<backbone>_<regime>/   model, weights, history, validation metrics
├── test/<backbone>_<regime>/       test metrics, confusion matrices
├── cost/                           cost_profile.{json,csv}
├── logs/                           per-run stdout/stderr
└── tables/                         summary.csv and the .tex tables of the paper
```

Besides the segment-level metrics, `test.py` also reports
**spectrogram-level** metrics obtained by majority voting over the segments of
each recording, which is how the classifier is meant to be used in
deployment.

## 7. Files

| File | Purpose |
| --- | --- |
| `common.py` | Shared configuration, recording-level split, weighting, data pipelines, metrics, plots |
| `backbones.py` | Registry of the compared feature extractors |
| `train.py` | Trains one (backbone, regime) configuration |
| `test.py` | Evaluates one configuration on the held-out test partition |
| `profile_backbones.py` | Parameters, MACs, model size, GPU and CPU latency |
| `run_benchmark.py` | Driver over the whole grid |
| `make_tables.py` | Aggregates results into the tables and figures of the paper |
