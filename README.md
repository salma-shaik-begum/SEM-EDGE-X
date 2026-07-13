# SEM-EDGE-X

# INTeNT-aWaRe Semantic Edge Intelligence for Autonomous 6G Vehicular and UAV Communication Networks

---

## Scientific Reports Software Repository

**Version:** 1.0.0

**Author:** Shaik Salma Begum

**ORCID:** https://orcid.org/0009-0009-7776-0001

**License:** MIT License

---

# Project Overview

SEM-EDGE-X (Semantic Edge Intelligence eXtended) is a modular semantic
communication framework designed for autonomous 6G vehicular and UAV
communication networks.

The framework integrates:

- CNN-based Semantic Encoding
- Semantic Feature Extraction
- Bayesian Semantic Priority Estimation
- Semantic Memory Learning
- Semantic Memory Retrieval
- Semantic Memory Fusion
- Adaptive Semantic Routing
- Predictive Resource Allocation
- Dynamic Trust Management
- Human-in-the-Loop (HITL)
- Distributed Multi-Agent Coordination

This repository accompanies the Scientific Reports manuscript:

**INTeNT-aWaRe Semantic Edge Intelligence for Autonomous 6G Vehicular and UAV Communication Networks**

The repository has been prepared to ensure complete experimental
reproducibility and long-term software availability.

---

# Repository Objectives

This repository provides:

- Complete SEM-EDGE-X implementation
- Source code
- Experimental framework
- Baseline implementations
- Statistical analysis
- Ablation studies
- Mobility simulations
- Figure generation
- Table generation
- Documentation
- Reproducibility resources

---

# Key Features

## Semantic Intelligence

- CNN-based semantic encoding
- Semantic feature extraction
- Bayesian semantic priority estimation
- Semantic memory learning
- Semantic memory retrieval
- Semantic memory fusion

## Edge Intelligence

- Adaptive semantic routing
- Predictive resource allocation
- Edge scheduling
- Multi-agent coordination

## Human Intelligence

- Human-in-the-Loop validation
- Confidence-aware semantic decisions
- Human feedback integration

## Trust Management

- Dynamic trust engine
- Trust-aware routing
- Semantic confidence estimation

## Experimental Evaluation

The framework evaluates:

- Latency
- Energy Consumption
- Throughput
- Semantic Accuracy
- Fairness
- Scalability
- SNR Robustness
- Baseline Comparison
- Ablation Studies
- Statistical Analysis

---

# SEM-EDGE-X Processing Pipeline

```text
Input Images
      |
      v
Dataset Loading
      |
      v
Dataset Validation
      |
      v
Image Preprocessing
      |
      v
Semantic Feature Extraction
      |
      v
CNN Semantic Encoder
      |
      v
Bayesian Semantic Priority
      |
      v
Semantic Memory Bank
      |
      v
Semantic Memory Learning
      |
      v
Semantic Memory Retrieval
      |
      v
Semantic Memory Fusion
      |
      v
Adaptive Semantic Router
      |
      v
Predictive Resource Allocation
      |
      v
Dynamic Trust Engine
      |
      v
Human-in-the-Loop
      |
      v
Multi-Agent Coordination
      |
      v
Network Simulator
      |
      v
Performance Evaluation
      |
      v
Statistical Analysis
```

---

# Repository Structure

```text
SEM-EDGE-X/
|
|-- src/
|-- datasets/
|-- figures/
|-- models/
|-- notebooks/
|-- outputs/
|-- results/
|-- statistics/
|-- tables/
|-- docs/
|
|-- requirements.txt
|-- LICENSE
|-- CITATION.cff
|-- CHANGELOG.md
|-- config.py
```

---

# Software Statistics

| Item | Value |
|------|------:|
| Python Modules | 37 |
| Approximate Source Lines | ~5000 |
| Baseline Frameworks | 4 |
| Mobility Models | 2 |
| Ablation Modules | 2 |
| Statistical Analysis | Included |

---

**README Part 1 Completed**

---

# System Requirements

## Hardware Requirements

| Component | Recommended |
|-----------|-------------|
| Processor | Intel Core i5 / AMD Ryzen 5 or higher |
| Memory | 8 GB minimum (16 GB recommended) |
| GPU | Optional (CUDA supported if available) |
| Storage | 10 GB free disk space |

The framework has been validated primarily using **Google Colab**, but it can also be executed on local Linux, Windows, or macOS systems with the required Python environment.

---

## Software Requirements

| Software | Version |
|----------|---------|
| Python | 3.12+ |
| NumPy | 2.0+ |
| Pandas | 2.2+ |
| SciPy | Latest stable |
| Scikit-learn | Latest stable |
| PyTorch | 2.x |
| TorchVision | Compatible with installed PyTorch |
| OpenCV | Latest stable |
| Pillow | Latest stable |
| Matplotlib | Latest stable |
| NetworkX | Latest stable |
| Joblib | Latest stable |
| tqdm | Latest stable |
| PyYAML | Latest stable |

---

# Installation

## Clone the Repository

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/SEM-EDGE-X.git
cd SEM-EDGE-X
```

---

## Install Dependencies

Install all required Python packages using:

```bash
pip install -r requirements.txt
```

If you are using Google Colab, upload or mount the repository and execute the installation command in a notebook cell.

---

# Google Colab Setup

Mount Google Drive:

```python
from google.colab import drive
drive.mount('/content/drive')
```

Navigate to the project directory:

```python
%cd /content/drive/MyDrive/SEM-EDGE-X
```

Verify the repository structure:

```python
from pathlib import Path

project = Path('/content/drive/MyDrive/SEM-EDGE-X')
print(project.exists())
```

---

# Installing Additional Packages

If required, install additional dependencies:

```bash
pip install torch torchvision
pip install opencv-python-headless
pip install scikit-learn
pip install matplotlib
```

---

# Repository Configuration

The primary configuration file is:

```text
config.py
```

This file stores project-level paths and configuration settings used by the SEM-EDGE-X framework.

---

# Directory Overview

```text
SEM-EDGE-X/
│
├── src/
├── datasets/
├── models/
├── notebooks/
├── outputs/
├── figures/
├── tables/
├── statistics/
├── docs/
├── requirements.txt
├── LICENSE
├── CITATION.cff
└── config.py
```

---

# Software Environment

The experimental results reported in the accompanying manuscript were generated using a Python-based implementation executed in Google Colab.

The framework is fully modular and can also be executed on local workstations with equivalent software dependencies.

---

**README Part 2A Completed**

---

# Dataset Preparation

The SEM-EDGE-X framework has been evaluated using two publicly available benchmark datasets.

## Dataset 1: KITTI Vision Benchmark Suite

Official Website:
https://www.cvlibs.net/datasets/kitti/

Purpose:
- Autonomous driving scenes
- Road environments
- Vehicle perception
- Semantic communication evaluation

---

## Dataset 2: UAVDT Benchmark

Official Website:
https://sites.google.com/view/davian-uavdt/

Purpose:
- UAV surveillance
- Low-altitude aerial imagery
- Dynamic traffic scenes
- Semantic edge intelligence evaluation

---

# Expected Dataset Structure

```text
datasets/
│
├── KITTI/
│   ├── training/
│   ├── testing/
│   └── labels/
│
└── UAVDT/
    ├── images/
    ├── annotations/
    └── labels/
```

---

# Dataset Validation

Execute:

```bash
python src/dataset_validator.py
```

This verifies:

- Dataset availability
- Folder integrity
- Image count
- Annotation consistency

---

# Image Preprocessing

The preprocessing pipeline performs:

- Image loading
- Image resizing
- Pixel normalization
- Semantic feature extraction

Input Image Size:

```text
224 × 224 pixels
```

Pixel values are normalized before semantic encoding.

---

# Running the Complete Framework

The complete framework can be executed using:

```bash
python src/main.py
```

or within Google Colab:

```python
!python src/main.py
```

---

# Recommended Execution Order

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
14. hitl_controller.py
15. multi_agent.py
16. network_simulator.py
17. baselines.py
18. final_comparison.py
19. statistical_analysis.py

---

# Generated Outputs

Successful execution produces:

- Performance CSV files
- Statistical summaries
- ANOVA reports
- Tukey HSD results
- Confidence intervals
- Ablation study results
- Baseline comparison reports
- Figures
- Tables

---

# Output Directories

```text
outputs/
figures/
tables/
statistics/
results/
```

All generated files are automatically saved into their corresponding directories.

---

# Reproducibility

All experiments described in the accompanying manuscript can be reproduced using the provided source code, configuration files, publicly available datasets, and execution workflow documented in this repository.

---

**README Part 2B Completed**

---

# Source Code Documentation

The SEM-EDGE-X software is organized as a modular framework in which every
major component performs an independent function while exchanging semantic
information through standardized interfaces.

Each module can be executed independently for testing or collectively through
`src/main.py`.

---

# Core Data Processing Modules

## dataset_loader.py

Purpose

- Loads KITTI dataset
- Loads UAVDT dataset
- Scans image directories
- Counts available samples
- Initializes the experimental dataset

Primary Output

- Dataset metadata
- Image lists

---

## dataset_validator.py

Purpose

- Validates dataset integrity
- Detects missing files
- Verifies folder structure
- Confirms dataset consistency

Primary Output

- Validation report

---

## preprocessing.py

Purpose

- Image loading
- Image resizing
- Pixel normalization
- Image preprocessing

Input

- RGB Images

Output

- Normalized 224×224 images

---

# Semantic Representation Modules

## semantic_feature_extractor.py

Purpose

- Extract semantic visual descriptors
- Compute semantic characteristics
- Prepare features for semantic encoding

Output

- Semantic feature vectors

---

## cnn_encoder.py

Purpose

- CNN-based semantic embedding extraction
- Feature representation learning

Output

- Deep semantic embeddings

---

## semantic_encoder.py

Purpose

- Compress semantic information
- Produce compact semantic vectors

Output

- Encoded semantic representations

---

# Bayesian Semantic Intelligence

## bayesian_priority.py

Purpose

- Compute semantic priority
- Bayesian posterior estimation
- Uncertainty estimation

Output

- Semantic priority score
- Confidence estimation

---

# Semantic Memory Framework

## semantic_memory_bank.py

Purpose

- Persistent semantic memory storage
- Memory indexing
- Duplicate detection

---

## semantic_memory_learning.py

Purpose

- Update semantic knowledge
- Learn new semantic embeddings

---

## semantic_memory_retrieval.py

Purpose

- Retrieve similar semantic memories
- Similarity matching

---

## semantic_memory_fusion.py

Purpose

- Fuse historical and current semantic knowledge
- Adaptive semantic refinement

---

**README Part 3A Completed**

---

# Edge Intelligence Modules

## semantic_router.py

Purpose

- Semantic-aware edge routing
- Adaptive routing decisions
- Intent-aware node selection

Primary Functions

- Route score computation
- Adaptive threshold selection
- Edge node assignment

Output

- Selected edge node
- Routing statistics

---

## resource_allocator.py

Purpose

- Predictive resource allocation
- Dynamic CPU allocation
- Memory scheduling
- Bandwidth-aware scheduling

Primary Functions

- Resource estimation
- Priority scheduling
- Capacity management

Output

- Resource allocation plan

---

## dynamic_trust_engine.py

Purpose

- Dynamic trust computation
- Trust score updating
- Reliability estimation

Output

- Trust score

---

# Human Intelligence Modules

## hitl_controller.py

Purpose

- Human-in-the-Loop decision support
- Confidence threshold checking
- Human intervention triggering

Output

- HITL decisions

---

## hitl_wrapper.py

Purpose

- Wrapper interface for HITL execution
- Integration with the semantic pipeline

---

## human_feedback_manager.py

Purpose

- Store reviewer feedback
- Update semantic confidence
- Maintain feedback history

---

## human_review_engine.py

Purpose

- Human review management
- Decision validation
- Manual semantic verification

---

# Distributed Intelligence

## multi_agent.py

Purpose

- Multi-agent coordination
- Distributed decision making
- Conflict resolution

Primary Capabilities

- Cooperative scheduling
- Consensus generation
- Agent communication

Output

- Coordinated scheduling decisions

---

# Communication and Network Simulation

## network_simulator.py

Purpose

- Simulate semantic communication
- Evaluate network performance
- Compute latency
- Estimate throughput
- Evaluate energy consumption

Performance Metrics

- Latency
- Throughput
- Energy
- Semantic Accuracy
- SNR Robustness

---

**README Part 3B Completed**

---

# Mobility Modules

## sumo_mobility.py

Purpose

- Simulates vehicular mobility using SUMO
- Generates dynamic vehicle trajectories
- Evaluates semantic communication under road traffic conditions

Output

- Vehicle mobility traces
- Mobility performance statistics

---

## uav_mobility.py

Purpose

- Simulates UAV mobility
- Models aerial movement patterns
- Evaluates semantic communication in UAV networks

Output

- UAV mobility traces

---

# Baseline Frameworks

## baselines.py

Purpose

Provides baseline implementations for comparison with SEM-EDGE-X.

Implemented Baselines

- Cloud Computing
- Multi-access Edge Computing (MEC)
- DeepSC
- AI-Edge

Evaluation Metrics

- Latency
- Throughput
- Energy Consumption
- Semantic Accuracy

---

## final_comparison.py

Purpose

- Compares SEM-EDGE-X against all baseline methods
- Generates comparative performance summaries
- Produces publication-ready figures and tables

Output

- Comparison plots
- Performance tables

---

# Ablation Studies

## ablation_comparison.py

Purpose

- Component-wise ablation analysis
- Quantifies contribution of each framework module

---

## burst_ablation.py

Purpose

- Evaluates burst-load behaviour
- Compares centralized and distributed scheduling
- Measures fairness and robustness under overload

---

# Performance Evaluation

## evaluator.py

Purpose

- Executes complete evaluation pipeline
- Generates experiment summaries

Output

- Consolidated performance reports

---

# Statistical Analysis

## statistical_analysis.py

Purpose

- Performs statistical validation of experimental results

Implemented Analyses

- ANOVA
- Confidence Intervals
- Tukey HSD
- Effect Size Analysis
- Jain's Fairness Index

Generated Outputs

- Statistical summary tables
- Significance reports

---

## pareto_analysis.py

Purpose

- Multi-objective Pareto analysis
- Trade-off analysis between latency, energy, and semantic accuracy

Output

- Pareto frontier
- Optimal operating points

---

# Main Execution Module

## main.py

Purpose

- Entry point of the SEM-EDGE-X framework
- Coordinates all framework modules
- Executes the complete experimental pipeline

Typical Execution

```bash
python src/main.py
```

---

# Overall Workflow

```text
Dataset Loader
      ↓
Dataset Validator
      ↓
Preprocessing
      ↓
Semantic Feature Extraction
      ↓
CNN Semantic Encoder
      ↓
Bayesian Semantic Priority
      ↓
Semantic Memory Framework
      ↓
Semantic Router
      ↓
Resource Allocator
      ↓
Dynamic Trust Engine
      ↓
Human-in-the-Loop
      ↓
Multi-Agent Coordination
      ↓
Network Simulator
      ↓
Baseline Comparison
      ↓
Statistical Analysis
      ↓
Figures, Tables and Reports
```

---

# Source Code Summary

| Category | Modules |
|----------|--------:|
| Dataset Processing | 3 |
| Semantic Representation | 6 |
| Semantic Memory | 4 |
| Edge Intelligence | 3 |
| Human Intelligence | 3 |
| Distributed Intelligence | 1 |
| Network Simulation | 1 |
| Mobility | 2 |
| Baseline Frameworks | 2 |
| Ablation Studies | 2 |
| Statistical Analysis | 2 |
| Evaluation | 1 |
| Main Execution | 1 |

Total Python Modules: **37**

---

**README Part 3C Completed**

---

# Experimental Evaluation

The SEM-EDGE-X framework has been evaluated using comprehensive experiments
covering autonomous vehicular and UAV communication scenarios.

## Evaluation Metrics

- End-to-End Latency
- Energy Consumption
- Network Throughput
- Semantic Accuracy
- Semantic Similarity
- SNR Robustness
- Resource Utilization
- Scalability
- Jain's Fairness Index
- Human-in-the-Loop Trigger Rate

---

# Baseline Frameworks

Experimental comparisons include the following reference frameworks:

| Framework | Description |
|-----------|-------------|
| Cloud | Centralized cloud processing |
| MEC | Multi-access Edge Computing |
| DeepSC | Deep Semantic Communication |
| AI-Edge | Artificial Intelligence Edge Computing |
| SEM-EDGE-X | Proposed Framework |

---

# Statistical Validation

The repository contains complete statistical validation including:

- Analysis of Variance (ANOVA)
- Confidence Intervals
- Tukey HSD Multiple Comparison
- Effect Size Analysis
- Jain's Fairness Index

Generated statistical reports are available in:

```text
statistics/
```

---

# Figures

The repository includes scripts to reproduce all publication-quality figures.

Examples include:

- Latency comparison
- Energy comparison
- Throughput comparison
- Semantic accuracy comparison
- Scalability analysis
- SNR robustness
- Pareto analysis
- Ablation comparison

Generated figures are stored in:

```text
figures/
```

---

# Tables

The repository automatically generates the tables reported in the manuscript.

Examples include:

- Performance comparison
- Baseline comparison
- Ablation results
- Statistical summaries

Generated tables are stored in:

```text
tables/
```

---

# Reproducibility Checklist

| Item | Status |
|------|:------:|
| Source Code | ✓ |
| Experimental Pipeline | ✓ |
| Configuration Files | ✓ |
| Public Dataset References | ✓ |
| Figure Generation | ✓ |
| Table Generation | ✓ |
| Statistical Analysis | ✓ |
| Documentation | ✓ |
| License | ✓ |
| Citation File | ✓ |

---

# Citation

If you use SEM-EDGE-X in your research, please cite both:

1. The software repository.
2. The associated Scientific Reports manuscript.

The repository includes:

- CITATION.cff
- LICENSE
- Code Availability Statement
- Data Availability Statement

---

# Repository Contents

```text
SEM-EDGE-X/
│
├── src/
├── datasets/
├── docs/
├── figures/
├── models/
├── notebooks/
├── outputs/
├── results/
├── statistics/
├── tables/
├── LICENSE
├── CITATION.cff
├── CHANGELOG.md
├── requirements.txt
└── README.md
```

---

# License

This software is distributed under the MIT License.

See the LICENSE file for complete terms.

---

# Author

**Shaik Salma Begum**

ORCID:
https://orcid.org/0009-0009-7776-0001

---

# Repository DOI

After publication, an archived version of this repository will be released
through Zenodo and assigned a permanent DOI.

Repository URL (update after creating GitHub repository):

https://github.com/YOUR_GITHUB_USERNAME/SEM-EDGE-X

---

# Acknowledgements

The author gratefully acknowledges the developers and maintainers of the
publicly available KITTI and UAVDT benchmark datasets, along with the
open-source Python ecosystem used in developing the SEM-EDGE-X framework.

---

# Future Work

Future extensions of SEM-EDGE-X include:

- Transformer-based semantic encoders
- Large Vision-Language Models
- Federated semantic learning
- Semantic security against adversarial attacks
- Cross-layer semantic optimization
- Real-time 6G testbed deployment

---

# Contact

For questions regarding the implementation or reproducibility of the
SEM-EDGE-X framework, please contact the repository author.

Author:
Shaik Salma Begum

ORCID:
https://orcid.org/0009-0009-7776-0001

---

**End of README**
