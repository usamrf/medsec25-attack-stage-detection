# Detecting Attack Stages in IoMT Traffic: Experiment Code

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25642805.svg)](https://doi.org/10.5281/zenodo.25642805)

Code and results for the paper *Detecting Attack Stages in Cyberattacks within IoMT Environments* (A. Alotaibi and M. Alshammari, manuscript in preparation for *Electronics*, MDPI).

The code trains five classifiers to recognize the attack stage of network flows in the public MedSec-25 dataset. It then analyzes the direction of the errors along the attack life cycle and tests how the results depend on oversampling, port features, and the train–test split.

> **Scope.** This is a re-implementation written for the revised manuscript. All numbers in the revised manuscript come from this code. An earlier version of the manuscript used a different implementation, so its numbers differ slightly.

## Data

The dataset is not included. Download `MedSec-25.csv` from [Kaggle](https://www.kaggle.com/datasets/abdullah001234/medsec-25-iomt-cybersecurity-dataset) (CC BY-SA 4.0). It is described in W. Almobaideen et al., "MedSec-25: Creating an IoMT Dataset for a Healthcare IoT Environment", BCCA 2025, doi: [10.1109/BCCA66705.2025.11229535](https://doi.org/10.1109/BCCA66705.2025.11229535).

## Quick start

```bash
pip install -r requirements.txt
./run_all.sh path/to/MedSec-25.csv
```

The full run takes about 40 minutes on four CPU cores. To rebuild the tables and figures from the saved results only, run `python analyze.py && python figures.py`.

## Experiments

| Name | Content | Output |
|---|---|---|
| `main` | Five classifiers, stratified 80/20 split, SMOTE on training data, 25 features | `results/main.json` |
| `ablation` | Random Forest and Decision Tree without resampling, with class weights, and without ports | `results/ablation.json` |
| `repeats` | The same two models on five further random splits, with and without SMOTE | `results/repeats.json` |
| `temporal` | Training on the earliest 80% of each stage and testing on the latest 20% | `results/temporal.json` |
| `importance` | Permutation importance under both splits | `results/importance.json` |

Each result file holds the confusion matrices, so every metric in the paper can be recomputed. The random seed is 42, except for `repeats` (0–4). Training times depend on the hardware.

## Layout

| Path | Content |
|---|---|
| `common.py` | Data loading, splits, preprocessing, model settings |
| `run_experiments.py` | Experiments |
| `analyze.py` | Metrics, `tables/*.csv`, confusion matrices |
| `figures.py` | Other result figures |

## License and citation

The code is released under the MIT License. Please cite the archived version, DOI [10.5281/zenodo.25642805](https://doi.org/10.5281/zenodo.25642805), together with the paper.
