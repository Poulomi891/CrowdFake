# CrowdFake: Random-Face Bounding-Box Corruption

`crowdfake_corruptions.py` provides a unified pipeline for generating random-face bounding-box corruptions (BBC-R) across the three CrowdFake manipulation types.

## Dataset and face selection

Each input image must have a corresponding JSON file with the same base filename containing face coordinates and indices.

| Type | Input folder | Excluded faces | Base images |
|---|---|---|---:|
| FR – Intra-image face replication | `replicated_groupphotos` | Source (0), destination (1) | 3,000 |
| FM – Intra-image face morphing | `morphed_groupphotos` | Source (0), destination (1) | 3,000 |
| CR – Inter-image cross-identity synthesis | `synthetic_groupphotos` | Manipulated destination (0) | 3,000 |

One eligible face is randomly selected per image and its bounding box is used across all corruption types and severity levels. Images without an eligible face are skipped by default.

## Corruptions

| Category | Types |
|---|---|
| Noise | Gaussian, shot, impulse |
| Blur | Defocus, glass, motion, zoom |
| Environmental | Fog, frost, snow |
| Geometric | Elastic transformation |
| Digital | Brightness, contrast, pixelation, JPEG compression |

The pipeline applies 15 corruptions at five severity levels (1–5), producing up to 75 variants per image, 225,000 per manipulation type, and **675,000 corrupted images** in total.

## Installation

```bash
pip install numpy opencv-python imagecorruptions tqdm
```

## Usage

Generate corruptions for all three manipulation types:

```bash
python crowdfake_corruptions.py --dataset-root /path/to/CrowdFake --output-dir corrupted_groupphotos
```

Process only FR (replace `FR` with `FM` or `CR` as needed):

```bash
python crowdfake_corruptions.py --dataset-root /path/to/CrowdFake --manipulations FR
```

Optional arguments: `--workers 4` for parallel processing, `--seed 42` for reproducibility, and `--limit 5` to test five images per manipulation.

## Output

```text
corrupted_groupphotos/
├── replicated_groupphotos/
├── morphed_groupphotos/
└── synthetic_groupphotos/
```

Each manipulation folder contains `noise`, `blur`, `environmental`, `geometric`, and `digital` subfolders. Successful outputs are saved as `<image_name>__<corruption>__<severity>.jpg` with corresponding JSON annotations containing the original face metadata, corruption type, severity, selected face index, bounding-box coordinates, and processing status. Failed variants are recorded in JSON.

**Scope:** This script generates random-face bounding-box corruptions for manipulated images only. Target-face corruption, landmark-based face-specific corruption, and real-image corruption are not included.
