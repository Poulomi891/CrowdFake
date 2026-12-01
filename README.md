# CrowdFake: Advancing Face Manipulation Detection from Portraits to Group Photographs

**Sharayu Borade, Poulomi Bhattacharya, Akshay Agarwal**
Department of Data Science and Engineering, IISER Bhopal, India

**Paper:** TBA &nbsp;|&nbsp; **Dataset:** [Google Drive](https://drive.google.com/drive/folders/1pEiQvEwn6peBqZoqFNkxU9Vju3kV9CWy?usp=drive_link)

<p align="center">
  <img src="assets/crowdfake_samples.jpg" width="85%" alt="A CrowdFake group photograph and its FR, FM and CR versions">
</p>
<p align="center"><em>A real group photograph from CrowdFake (REAL) and its three manipulated versions: intra-image face replication (FR), intra-image face morphing (FM) and inter-image cross-identity synthesis (CR). Each manipulated image contains exactly one manipulated face (pink box).</em></p>

## Overview

Deepfake manipulation has undergone a fundamental shift, from controlled, single-face synthesis to subtle, localized alterations concealed within complex multi-person scenes. Despite this evolution, state-of-the-art detectors remain anchored to idealized training conditions, relying on clean, portrait-style data that fails to reflect the noise, compression, and blur endemic to real-world imagery. This mismatch is particularly severe in group photographs, where crowded spatial contexts further suppress discriminative forensic cues, exposing a critical robustness gap in current detection paradigms. To systematically characterize and address this gap, we introduce **CrowdFake**, the first benchmark dedicated to evaluating deepfake detection under realistic corruption settings in multi-person images. Our dataset advances the field along two axes: it is the first to introduce localized face manipulations within group photographs via three principled attack pipelines, intra-image face replication, morphing, and external identity face synthesis, and it subjects these manipulations to a comprehensive suite of real-world corruptions, decoupling detector reliance on manipulation-specific artefacts in favour of generalized alteration cues. Extensive benchmarking of state-of-the-art detectors, coupled with cross-dataset generalization experiments, reveals consistent and significant performance degradation under corrupted, multi-face conditions. These findings expose fundamental limitations in existing forensic models and establish a compelling case for corruption-aware, context-sensitive training to enable robust deepfake detection in the wild.

**Highlights**

- Proposed a large-scale dataset for face manipulation in group photographs.
- Introduced three realistic localized face manipulation pipelines.
- Revealed major detector robustness gaps under real-world corruptions.

## Contents

- [Repository structure](#repository-structure)
- [Dataset](#dataset)
- [Installation](#installation)
- [Generating the manipulations](#generating-the-manipulations)
- [Generating the corruptions](#generating-the-corruptions)
- [Benchmark protocol](#benchmark-protocol)
- [Results](#results)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)
- [License and terms of use](#license-and-terms-of-use)
- [Contact](#contact)

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── assets/
│   └── crowdfake_samples.jpg
├── generation/                     # Stage 1: localized face manipulations
│   ├── FR_generation.py            # Intra-image Face Replication (FR)
│   ├── Morph_generation.py         # Intra-image Face Morphing (FM)
│   └── CR_generation.py            # Inter-image Cross-identity Synthesis (CR)
├── corruption/                     # Stage 2: real-world image corruptions
│   ├── crowdfake_corruptions.py
│   └── README.md
└── CrowdFake/                      # Dataset: download from Google Drive and place here (see Download)
    ├── README.md                   # Dataset card: structure, annotations, face indices
    ├── Real_groupphotos/
    ├── replicated_groupphotos/
    ├── morphed_groupphotos/
    └── synthetic_groupphotos/
```

## Dataset

### Base (clean) dataset

The base dataset consists of 3,000 real group photographs from the Images of Groups dataset [Gallagher and Chen, 2009] and 9,000 manipulated group photographs, 3,000 for each manipulation type. Each manipulated photograph contains one manipulated face; all other faces and the surrounding scene are left unchanged.

| Subset | Abbr. | Folder | Images |
|---|---|---|---:|
| Real group photographs | REAL | `Real_groupphotos` | 3,000 |
| Intra-image Face Replication | FR | `replicated_groupphotos` | 3,000 |
| Intra-image Face Morphing | FM | `morphed_groupphotos` | 3,000 |
| Inter-image Cross-identity Synthesis | CR | `synthetic_groupphotos` | 3,000 |
| **Total** | | | **12,000** |

- **FR:** a source face from the same group image is aligned to a target face using facial landmarks and blended to create an identity replication.
- **FM:** faces within the group photo are morphed by combining their landmarks and appearance.
- **CR:** faces from an external dataset (Human Faces [Gupta, 2020]) are aligned to the target face and seamlessly blended into the group image to replace the original identity.

### Corrupted sets

Every image is further corrupted with 15 corruption types at 5 severity levels, in two modes:

- **Bounding Box Corruption (BBC):** the corruption is applied to a rectangular region over a selected face.
- **Face-Specific Corruption (FSC):** the corruption is restricted to facial pixels, using a landmark-based convex-hull mask from MediaPipe Face Mesh.

For each manipulated image, corruptions are applied both to a randomly selected face (**R**) and to the manipulated (target) face (**T**); for real images, to a randomly selected face. Faces are localized with a YOLO-based face detector.

| Set | REAL | FR | FM | CR | Total |
|---|---:|---:|---:|---:|---:|
| Bounding Box Corruption (BBC-R + BBC-T) | 225,000 | 450,000 | 450,000 | 450,000 | 1,575,000 |
| Face-Specific Corruption (FSC-R + FSC-T) | 225,000 | 450,000 | 450,000 | 450,000 | 1,575,000 |
| Clean (non-corrupted) | 3,000 | 3,000 | 3,000 | 3,000 | 12,000 |
| **Total** | | | | | **3,162,000** |

Per image: 15 corruptions × 5 severities = 75 variants per face selection. To avoid storing and redistributing all variants, corrupted images are generated on demand (see [Generating the corruptions](#generating-the-corruptions)).

### Download

The base dataset (12,000 JPEG images with one JSON annotation each, about 2 GB) can be downloaded from Google Drive:

**<https://drive.google.com/drive/folders/1pEiQvEwn6peBqZoqFNkxU9Vju3kV9CWy?usp=drive_link>**

**License agreement:** 
Access to the dataset requires a signed license agreement. Please visit our research page, https://tbvl22.github.io/website/datasets.html, where you will find the license agreement. Sign the agreement and send it by email to akagarwal@iiserb.ac.in to get access to the Google Drive link of the dataset

After downloading, place the dataset in the `CrowdFake/` folder of this repository, so that the four subfolders sit directly inside it:

```text
CrowdFake/
├── README.md
├── Real_groupphotos/
├── replicated_groupphotos/
├── morphed_groupphotos/
└── synthetic_groupphotos/
```

### File naming and annotations

Every image has a JSON annotation with the same base name. The full annotation format is described in the dataset card, [`CrowdFake/README.md`](CrowdFake/README.md).

| Subset | Image file | Manipulation |
|---|---|---|
| REAL | `real<N>.jpg` | none |
| FR | `real<N>_replicated_0_to_1.jpg` | face `0` is replicated onto face `1` |
| FM | `real<N>_morphed_0_1_to_1.jpg` | faces `0` and `1` are morphed; the result replaces face `1` |
| CR | `replicated_<source>_to_real<N>_0_to_0.jpg` | face `0` of external image `<source>` replaces face `0` |

- Face indices are zero-based and count faces from left to right (faces are sorted by the x-coordinate of their bounding box).
- `real<N>` identifies the original group photograph. All four versions of a scene (REAL, FR, FM and CR) share the same `real<N>` ID, so a scene-disjoint split must keep them in the same partition.
- To locate the manipulated face in an FR or FM image, use `destination_bbox`, or `face_coordinates[destination_yolo_pos]` when `destination_yolo_pos` is not `null`. `face_coordinates` is ordered by the YOLO detections, and in some images its position `1` is not the manipulated face.
- CR annotations list the YOLO face boxes (`"source": "original"`, with `dst_index`). Where available, an additional entry with `"source": "replicated"` gives the blended region.

**Source datasets**

- **Images of Groups:** A. C. Gallagher and T. Chen, *Understanding Images of Groups of People*, IEEE CVPR, 2009, pp. 256–263.
- **Human Faces:** Gupta, A., *Human Faces*, Kaggle, 2020. <https://www.kaggle.com/datasets/ashwingupta3012/human-faces>

## Installation

Python 3.10:

```bash
conda create -n crowdfake python=3.10 -y
conda activate crowdfake
pip install -r requirements.txt
```

`requirements.txt` pins `scikit-image` to 0.19.x: the generation scripts need `channel_axis` (added in 0.19) and the `imagecorruptions` glass blur needs `multichannel` (removed after 0.19). With a newer scikit-image, every glass-blur variant fails.

**Models**

- **YOLOv8-Face** face detector. Pass the checkpoint with `--yolo-weights` (our experiments used a checkpoint named `face_tracker.pt`). Source: **TBA**.
- **InsightFace `buffalo_l`** landmark model. Downloaded automatically to `~/.insightface/models/` on first use.
- `--device cuda` runs InsightFace on the GPU and requires `onnxruntime-gpu`; use `--device cpu` with `onnxruntime` otherwise.

## Generating the manipulations

All three pipelines follow the same steps:

1. Detect faces with YOLOv8-Face.
2. Extract facial landmarks with InsightFace (`buffalo_l`, detection size 640 × 640).
3. Sort faces left to right so that source and destination faces are selected deterministically.
4. Align the source face (FR), the morphed face (FM) or the external face (CR) to the destination face.
5. Colour-match it to the destination region and blend it in using the destination face's convex-hull mask.

The full procedure is given in Algorithm 1 of the supplementary material. Run the commands from the repository root and pass all paths explicitly. The settings below are the ones used to build CrowdFake.

| Manipulation | Script | Source face(s) | Target face | Source of the inserted face |
|---|---|---|---|---|
| FR | `generation/FR_generation.py` | `0` | `1` | same group photograph |
| FM | `generation/Morph_generation.py` | `0` and `1` | `1` | same group photograph |
| CR | `generation/CR_generation.py` | `0` | `0` | Human Faces (external image) |

**FR: Intra-image Face Replication**

```bash
python generation/FR_generation.py \
    --yolo-weights /path/to/face_tracker.pt \
    --input-dir CrowdFake/Real_groupphotos \
    --output-dir outputs/replicated_groupphotos \
    --src-index 0 --dst-index 1 --device cuda
```

**FM: Intra-image Face Morphing.** The two source faces are averaged with α = 0.5. The script's default `--dst-index` is `2`, while CrowdFake uses `1`, so pass it explicitly:

```bash
python generation/Morph_generation.py \
    --yolo-weights /path/to/face_tracker.pt \
    --input-dir CrowdFake/Real_groupphotos \
    --output-dir outputs/morphed_groupphotos \
    --src1-index 0 --src2-index 1 --dst-index 1 --device cuda
```

**CR: Inter-image Cross-identity Synthesis.** Source images (`.jpg`/`.jpeg`) are paired with target images in sorted order. Target images must follow the dataset's `real<N>.jpg` naming:

```bash
python generation/CR_generation.py \
    --yolo-weights /path/to/face_tracker.pt \
    --source-dir /path/to/HumanFaces \
    --target-dir CrowdFake/Real_groupphotos \
    --output-dir outputs/synthetic_groupphotos \
    --src-index 0 --dst-index 0 --device cuda
```

Each script writes the manipulated image and a JSON file with the face coordinates and the source/destination face indices.

## Generating the corruptions

Corruptions use the [`imagecorruptions`](https://github.com/bethgelab/imagecorruptions) library [Michaelis et al., 2019] with the ImageNet-C severity settings [Hendrycks and Dietterich, 2019]. Corruption types and their parameters are listed below.

| Family | Corruption | Parameter(s) | s = 1 | s = 2 | s = 3 | s = 4 | s = 5 |
|---|---|---|---|---|---|---|---|
| Noise | Gaussian noise | std σ | 0.08 | 0.12 | 0.18 | 0.26 | 0.38 |
| | Shot noise | photon count λ ↓ | 60 | 25 | 12 | 5 | 3 |
| | Impulse noise | salt-and-pepper fraction | 0.03 | 0.06 | 0.09 | 0.17 | 0.27 |
| Blur | Defocus blur | (disk radius, alias σ) | (3, 0.1) | (4, 0.5) | (6, 0.5) | (8, 0.5) | (10, 0.5) |
| | Glass blur | (σ, max shift δ, iterations) | (0.7, 1, 2) | (0.9, 2, 1) | (1, 2, 3) | (1.1, 3, 2) | (1.5, 4, 2) |
| | Motion blur | (radius, σ) | (10, 3) | (15, 5) | (15, 8) | (15, 12) | (20, 15) |
| | Zoom blur | zoom factors (start → end, step) | 1.00 → 1.11, 0.01 | 1.00 → 1.15, 0.01 | 1.00 → 1.20, 0.02 | 1.00 → 1.24, 0.02 | 1.00 → 1.30, 0.03 |
| Environmental | Fog | (intensity, wibble-decay) | (1.5, 2) | (2.0, 2) | (2.5, 1.7) | (2.5, 1.5) | (3.0, 1.4) |
| | Frost | (image weight, frost weight) | (1, 0.4) | (0.8, 0.6) | (0.7, 0.7) | (0.65, 0.7) | (0.6, 0.75) |
| | Snow | (μ, σ, zoom, threshold, blur radius, blur σ, blend) | (0.1, 0.3, 3, 0.5, 10, 4, 0.8) | (0.2, 0.3, 2, 0.5, 12, 4, 0.7) | (0.55, 0.3, 4, 0.9, 12, 8, 0.7) | (0.55, 0.3, 4.5, 0.85, 12, 8, 0.65) | (0.55, 0.3, 2.5, 0.85, 12, 12, 0.55) |
| Geometric | Elastic transform | displacement α | 12.5 | 16.25 | 21.25 | 25.0 | 30.0 |
| Digital | Brightness | Δ added to HSV value (V) | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 |
| | Contrast | contrast factor ↓ | 0.4 | 0.3 | 0.2 | 0.1 | 0.05 |
| | JPEG compression | JPEG quality ↓ | 25 | 18 | 15 | 10 | 7 |
| | Pixelate | downscale factor ↓ | 0.6 | 0.5 | 0.4 | 0.3 | 0.25 |

↓ means that a lower value gives a stronger corruption.

The evaluation uses four corruption settings:

| Setting | Corrupted region | Selected face | Applied to |
|---|---|---|---|
| BBC-R | face bounding box | a randomly selected face | REAL, FR, FM, CR |
| BBC-T | face bounding box | the manipulated (target) face | FR, FM, CR |
| FSC-R | facial pixels (MediaPipe Face Mesh convex hull) | a randomly selected face | REAL, FR, FM, CR |
| FSC-T | facial pixels (MediaPipe Face Mesh convex hull) | the manipulated (target) face | FR, FM, CR |

[`corruption/crowdfake_corruptions.py`](corruption/crowdfake_corruptions.py) generates the random-face bounding-box corruptions (BBC-R) for FR, FM and CR. One face that is not involved in the manipulation is selected per image (fixed seed) and used for all 75 variants. See [`corruption/README.md`](corruption/README.md) for details.

```bash
# All three manipulation types
python corruption/crowdfake_corruptions.py --dataset-root CrowdFake --output-dir corrupted_groupphotos

# A single manipulation type (FR, FM or CR)
python corruption/crowdfake_corruptions.py --dataset-root CrowdFake --manipulations FR

# Quick test on 5 images per manipulation type
python corruption/crowdfake_corruptions.py --dataset-root CrowdFake --limit 5
```

| Option | Default | Description |
|---|---|---|
| `--dataset-root` | `.` | Folder containing the CrowdFake subfolders |
| `--output-dir` | `corrupted_groupphotos` | Output folder |
| `--manipulations` | `FR FM CR` | Manipulation types to process |
| `--fr-dir`, `--fm-dir`, `--cr-dir` | | Override an input folder |
| `--workers` | CPU count − 2 | Parallel worker processes |
| `--seed` | `42` | Seed for face selection and corruption noise |
| `--fallback` | `skip` | `skip` images without an eligible face, or use `any-face` |
| `--limit` | | Process at most N images per manipulation type |

Outputs are written to `<output-dir>/<manipulation folder>/<family>/<image>__<corruption>__<severity>.jpg`, where `<family>` is one of `noise`, `blur`, `environmental`, `geometric` and `digital`. Each image has a JSON file containing the original annotation plus the corruption type, severity, selected face and its bounding box. Failed variants are also recorded in JSON.

## Benchmark protocol

**Data split.** The dataset is partitioned into 70% training and 30% testing with no identity or scene overlap.

**Training configurations.** All models are trained exclusively on clean (non-corrupted) images, as binary real-vs-manipulated classifiers, in four configurations:

| Configuration | Training data |
|---|---|
| Only FR | REAL + FR |
| Only FM | REAL + FM |
| Only CR | REAL + CR |
| FR+FM+CR | REAL + FR + FM + CR (1:3 real-to-fake class imbalance) |

**Training settings.**

| Setting | Value |
|---|---|
| Input resolution | 224 × 224 |
| Normalization | ImageNet mean and standard deviation |
| Augmentation | random horizontal flips and 10° rotations |
| Optimizer | AdamW [Loshchilov and Hutter, 2017] |
| Learning rate | 1 × 10⁻⁴ |
| Weight decay | 1 × 10⁻⁵ |
| Loss | Cross-entropy |
| Batch size | 32 |
| Epochs | 50 |
| Framework | PyTorch |
| Hardware | NVIDIA GeForce RTX 4070 GPU, CUDA 12.6 |

**Evaluation.**

- *Clean:* models from all four configurations are evaluated on the clean FR, FM and CR test sets.
- *Robustness:* models trained on FR+FM+CR are evaluated on the corrupted FR, FM and CR test sets under BBC-R, BBC-T, FSC-R and FSC-T. For every corruption type, the F1-score is averaged over severity levels 1–5.
- *Corruption-aware training* (supplementary): clean training images are combined with corrupted samples from all 15 corruption types, and the model is evaluated on the corrupted FR+FM+CR test set (BBC-R).
- *Cross-dataset:* models trained on CrowdFake are evaluated on OpenForensics [Le et al., 2021] without fine-tuning, and vice versa (supplementary).

**Metric.** F1-score (%), which balances precision and recall and is robust to the class imbalance of the combined setting. Cross-dataset results additionally report accuracy, precision and recall.

**Detectors.**

| Detector | Reference |
|---|---|
| D³ | Yang et al., *D³: Scaling up deepfake detection by learning from discrepancy*, CVPR 2025 |
| ProDet | Cheng et al., *Can we leave deepfake data behind in training deepfake detector?*, NeurIPS 2024 |
| FreqNet | Tan et al., *Frequency-aware deepfake detection: Improving generalizability through frequency space domain learning*, AAAI 2024 |
| DFD-HR | Sun et al., *DFD-HR: Generalizable deepfake detection via hierarchical routing learning*, CVPR 2026 |
| ForensicsAdapter | Cui et al., *Forensics adapter: Adapting CLIP for generalizable face forgery detection*, CVPR 2025 |
| Xception | Chollet, *Xception: Deep learning with depthwise separable convolutions*, CVPR 2017 |


## Citation

If you use CrowdFake or this code, please cite:

```bibtex
@article{borade2026crowdfake,
  title={CrowdFake: Advancing face manipulation detection from portraits to group photographs},
  author={Borade, Sharayu and Bhattacharya, Poulomi and Agarwal, Akshay},
  journal={Pattern Recognition Letters},
  year={2026},
  publisher={Elsevier}
}

```

Please also cite the source datasets:

```bibtex
@inproceedings{gallagher2009understanding,
  title={Understanding images of groups of people},
  author={Gallagher, Andrew C and Chen, Tsuhan},
  booktitle={2009 IEEE Conference on Computer Vision and Pattern Recognition},
  pages={256--263},
  year={2009},
  organization={IEEE}
}

@misc{kaggledataset,
  author       = {Ashwin Gupta},
  title        = {Human Faces},
  year         = {2020},
  month        = {April},
  url          = {https://www.kaggle.com/datasets/ashwingupta3012/human-faces},
  note         = {Accessed: 2026-11-03}
}
```

## Acknowledgements

P. Bhattacharya is supported through the TCS PhD fellowship. The work is partially supported by the ANRF PMECRG grant number ANRF/ECRG/2024/001076/ENS.

## License and terms of use

CrowdFake is derived from the Images of Groups dataset and the Human Faces dataset, and its use is subject to the terms of those source datasets.

License: **TBA**

## Contact

Akshay Agarwal (corresponding author): akagarwal@iiserb.ac.in
