# Data Availability

## Data Availability Statement

The SEM-EDGE-X framework was evaluated using two publicly available benchmark
datasets widely adopted in autonomous driving and UAV vision research.

---

# Datasets

## 1. KITTI Vision Benchmark Suite

Dataset Name:
KITTI Vision Benchmark Suite

Website:
https://www.cvlibs.net/datasets/kitti/

Purpose:
Autonomous driving scenes including vehicles, roads, pedestrians, and urban
traffic environments.

Used For:
- Semantic feature extraction
- Semantic encoding
- Resource allocation evaluation
- Latency analysis
- Semantic accuracy evaluation

---

## 2. UAVDT Dataset

Dataset Name:
UAVDT (Unmanned Aerial Vehicle Benchmark)

Website:
https://sites.google.com/view/davian-uavdt/

Purpose:
Low-altitude UAV surveillance containing moving vehicles captured under
various weather, illumination, altitude, and viewpoint conditions.

Used For:
- UAV semantic communication
- Edge intelligence evaluation
- Mobility analysis
- Semantic routing
- Resource allocation

---

# Dataset Redistribution

The original datasets are the property of their respective authors and are
subject to their individual licenses.

Therefore, the datasets are NOT redistributed as part of this repository.

Researchers should download the datasets directly from the official dataset
websites listed above.

---

# Expected Dataset Directory Structure

datasets/

├── KITTI/
│   ├── training/
│   ├── testing/
│   └── labels/
│
└── UAVDT/
    ├── images/
    ├── annotations/
    └── labels/

---

# Preprocessing

The preprocessing pipeline performs the following operations:

- Image loading
- Dataset validation
- Image resizing
- Pixel normalization
- Semantic feature extraction
- CNN embedding generation

Input Image Size

224 × 224 pixels

Pixel Normalization

Images are normalized to the range [0,1].

---

# Reproducibility

All preprocessing operations are implemented within:

- dataset_loader.py
- dataset_validator.py
- preprocessing.py

The preprocessing workflow is fully deterministic and reproducible.

---

# Generated Data

The repository contains:

- Experimental outputs
- Statistical summaries
- Performance tables
- Figures
- Sample result files

No copyrighted dataset images are redistributed.

---

# Ethical and Legal Compliance

The repository complies with the licensing terms of the KITTI and UAVDT
datasets.

Users are responsible for complying with the individual dataset licenses
provided by the original dataset authors.
