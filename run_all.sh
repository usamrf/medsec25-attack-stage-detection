#!/bin/sh
set -e
for experiment in main ablation repeats temporal importance; do
    python run_experiments.py "$1" "$experiment"
done
python analyze.py
python figures.py
