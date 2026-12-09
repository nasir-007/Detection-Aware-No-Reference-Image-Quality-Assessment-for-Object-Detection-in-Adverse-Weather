# Detection-Aware No-Reference Image Quality Assessment for Object Detection in Adverse-Weather Driving

[![DOI](https://img.shields.io/badge/DOI-10.1109%2FACCESS.2026.3759791-blue)](https://doi.org/10.1109/ACCESS.2026.3759791)

Official code for the paper published in *IEEE Access*.

> Md. Nasir Uddin, F M Javed Mehedi Shamrat, Rayed Ghazawi, Mazen Omar Khairo, Xujuan Zhou.
> *IEEE Access*, 2026. DOI: [10.1109/ACCESS.2026.3759791](https://doi.org/10.1109/ACCESS.2026.3759791)

## Overview
A detection-aware NR-IQA framework that predicts object-detector failure from a single image,
before the detector runs. Sixteen interpretable descriptors (11 base + 5 physics-motivated
composite) are mapped to a failure-risk score by a Random Forest trained on YOLOv11n outcomes
collected under progressive, condition-specific degradation (Day, Night, Rain, Fog).

## Repository structure
```
.
├── src/                  # library code (dataset, features, degradation, models, baselines, evaluation)
├── experiments/          # one entry per result in §VI
├── figures/              # figure regeneration scripts
├── notebooks/
│   └── kaggle_original/  # original Kaggle notebooks (provenance)
├── data/                 # download instructions (benchmark on Zenodo)
├── results/              # small outputs backing the tables
├── paper/
│   ├── latex/            # final accepted LaTeX source
│   └── history/          # earlier manuscript versions
├── requirements.txt
└── CITATION.cff
```

## Data
Benchmark images and CSVs: https://doi.org/10.5281/zenodo.21850194 (see `data/README.md`).

## Environment
Experiments were run on Kaggle (NVIDIA T4/P100) with Python 3.12. See `requirements.txt`.

```bash
pip install -r requirements.txt
```

## Status
Code is being migrated from the original Kaggle notebooks into `src/` and `experiments/`.

## Citation
```bibtex
@article{uddin2026detectionaware,
  author  = {Uddin, Md. Nasir and Shamrat, F M Javed Mehedi and Ghazawi, Rayed and Khairo, Mazen Omar and Zhou, Xujuan},
  title   = {Detection-Aware No-Reference Image Quality Assessment for Object Detection in Adverse-Weather Driving},
  journal = {IEEE Access},
  year    = {2026},
  doi     = {10.1109/ACCESS.2026.3759791}
}
```
