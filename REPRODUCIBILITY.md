# Reproducibility Guide

## SEM-EDGE-X Framework

This repository has been prepared to ensure complete reproducibility of the
experiments reported in the manuscript:

**INTeNT-aWaRe Semantic Edge Intelligence for Autonomous 6G Vehicular and UAV Communication Networks**

---

# Software Environment

Programming Language

Python 3.12

Primary Framework

Python-based implementation executed using Google Colab.

Operating System

Linux

Major Libraries

- NumPy
- Pandas
- SciPy
- PyTorch
- TorchVision
- Scikit-learn
- OpenCV
- Pillow
- Matplotlib
- NetworkX
- Joblib
- PyYAML
- tqdm

Install all dependencies using:

pip install -r requirements.txt

---

# Hardware

Recommended Hardware

CPU:
Intel i5 / AMD Ryzen 5 or higher

RAM:
8 GB minimum
16 GB recommended

GPU:
Optional

Development Environment

Google Colab

---

# Project Structure

src/
figures/
tables/
statistics/
outputs/
models/
notebooks/
docs/

---

# Public Datasets

The experiments were conducted using publicly available datasets.

Dataset 1

KITTI Vision Benchmark

https://www.cvlibs.net/datasets/kitti/

Dataset 2

UAVDT Benchmark

https://sites.google.com/view/davian-uavdt/

Datasets are not redistributed with this repository.

---

# Dataset Preparation

1. Download KITTI.
2. Download UAVDT.
3. Place them inside:

datasets/

├── KITTI/
└── UAVDT/

4. Execute:

dataset_loader.py

5. Validate datasets using:

dataset_validator.py

---

# Preprocessing

The preprocessing pipeline performs:

- Image loading
- Validation
- Image resizing
- Pixel normalization
- Semantic feature extraction

Image Size

224 × 224

Normalization

Pixel values normalized to [0,1]

---

# Execution Pipeline

Recommended execution order:

1. dataset_loader.py
2. dataset_validator.py
3. preprocessing.py
4. semantic_feature_extractor.py
5. semantic_encoder.py
6. bayesian_priority.py
7. semantic_memory_bank.py
8. semantic_memory_learning.py
9. semantic_memory_retrieval.py
10. semantic_memory_fusion.py
11. semantic_router.py
12. resource_allocator.py
13. dynamic_trust_engine.py
14. multi_agent.py
15. hitl_controller.py
16. network_simulator.py
17. baselines.py
18. final_comparison.py
19. statistical_analysis.py

Alternatively,

python src/main.py

executes the integrated pipeline.

---

# Generated Outputs

Execution generates:

- CSV result files
- Figures
- Statistical summaries
- Baseline comparisons
- Ablation studies
- Performance tables

Outputs are stored in:

outputs/

---

# Statistical Analysis

The repository includes:

- ANOVA
- Confidence Intervals
- Tukey HSD
- Effect Size Analysis
- Jain's Fairness Index

---

# Baseline Methods

Experiments compare SEM-EDGE-X against:

- Cloud
- MEC
- DeepSC
- AI-Edge

---

# Mobility

Mobility evaluation includes:

- SUMO vehicular mobility
- UAV mobility simulation

---

# Randomness

Where random initialization is used, deterministic seeds are applied whenever possible to improve experiment reproducibility.

---

# Figures

Figures can be regenerated directly from the experimental outputs using the plotting modules included in this repository.

---

# Tables

All tables reported in the manuscript are generated automatically from the experimental CSV outputs.

---

# Reproducibility Checklist

✓ Source code included

✓ Experimental pipeline included

✓ Configuration included

✓ Statistical analysis included

✓ Baseline implementations included

✓ Figures reproducible

✓ Tables reproducible

✓ Public datasets referenced

✓ Documentation included

---

# Contact

Author

Shaik Salma Begum

ORCID

https://orcid.org/0009-0009-7776-0001

Repository Version

1.0.0
