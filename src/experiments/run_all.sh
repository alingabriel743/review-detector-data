#!/bin/sh
# Full experiment pipeline (order matters: E01 produces predictions/splits used later)
set -e
PY="${PYTHON:-python}"
export PYTHONWARNINGS=ignore HF_HUB_OFFLINE=1
for s in e01_main_cv e02_stats_calibration e03_generator_holdout e03b_logo_baselines e04_ablation_baselines \
         e05_feature_space e06_length_truncation e07_external_polished e09_retrieval e11_offtheshelf \
         e12_extractor_agreement e14_editor_rule paper_figures fig_retrieval; do
  echo "=== $s $(date +%H:%M:%S)"
  "$PY" $s.py
done
echo "=== ALL DONE $(date +%H:%M:%S)"
