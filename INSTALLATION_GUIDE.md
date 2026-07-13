# Installation Guide

## Overview

This document explains how to install and execute the SEM-EDGE-X framework.

---

## Requirements

- Python 3.12 or newer
- Google Colab or Linux/Windows/macOS
- Git

---

## Clone Repository

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/SEM-EDGE-X.git
cd SEM-EDGE-X
```

---

## Install Python Packages

```bash
pip install -r requirements.txt
```

or using Conda:

```bash
conda env create -f environment.yml
conda activate sem-edge-x
```

---

## Google Colab Setup

```python
from google.colab import drive
drive.mount('/content/drive')
```

```python
%cd /content/drive/MyDrive/SEM-EDGE-X
```

---

## Execute Framework

```bash
python src/main.py
```

---

## Expected Output

Successful execution generates:

- Figures
- Tables
- Statistical reports
- CSV files
- Performance summaries

These are stored under:

- outputs/
- figures/
- tables/
- statistics/
- results/

---

## Troubleshooting

- Verify dataset paths.
- Install all dependencies.
- Confirm Google Drive is mounted correctly.

End of Installation Guide