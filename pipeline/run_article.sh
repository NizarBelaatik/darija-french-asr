#!/usr/bin/env bash
# Every command of the article, in order. It needs the private recordings (docs/PRIVATE_DATA_FORMAT.md).
# With the public data only, follow the quick start of the README instead.
# Safe to rerun: finished trainings and predictions are skipped, an interrupted training resumes.
set -euo pipefail
cd "$(dirname "$0")"
PY=../.venv/bin/python
QWEN=../.venv-qwen/bin/python
H=../data_prep/harmonize/harmonize_doda.py

# 1. Corpus v7 and its locked split
[ -f data/v7/split.lock.json ] || { $PY 01_build_corpus.py --corpus v7; $PY 02_make_split.py --corpus v7; }

# 2. Harmonised corpus v7h (the word lists were reviewed by hand, see data_prep/harmonize)
[ -f data/v7h/split.lock.json ] || {
  $PY $H --set doda apply; $PY $H --set ours apply
  $PY 00_make_harmonized_corpus.py --src v7 --corpus v7h
}

# 3. Trainings. Run D (rank 8, v7, seed 42) was stopped early and is not evaluated in the article.
train()  { $PY   03_train.py       --corpus "$1" --run "$2" --seed "$3"; }
trainq() { $QWEN 03q_train_qwen.py --corpus "$1" --run Q    --seed "$2"; }
train v7 A 42; train v7 C 42; train v7h A 42
for seed in 42 123 2026; do
  train v7 B $seed; train v7 E $seed; trainq v7 $seed
  train v7h B $seed; train v7h E $seed; trainq v7h $seed
  train v7h B25 $seed; train v7h B50 $seed
done

# 4. Validation, then the test part
for part in val test; do
  final=$([ $part = test ] && echo --final || true)
  $PY 04_evaluate.py --corpus v7  --part $part $final --no-baselines
  $PY 04_evaluate.py --corpus v7h --part $part $final
  $PY 05_analyze.py --corpus v7h --part $part --compare-old v7
  $PY 06_compare_systems.py --corpus v7h --part $part $final --skip-eval
  $PY 07_repetition_guard.py --corpus v7h --old v7 --part $part $final
done
$PY 05_analyze.py --corpus v7 --part test_guard

# 5. Error analysis, statistics and figures
$PY 08_error_analysis.py
$PY 09_article_numbers.py
$PY 10_speaker_sensitivity.py
$PY 11_equivalence.py
$PY 12_fig_systems_means.py
$PY fig_data_size.py
