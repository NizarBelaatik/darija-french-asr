# Darija–French speech recognition: harmonisation, training and evaluation code

Code, configuration and public data for the article **“Domain-Adaptive and Latency-Aware Speech Recognition for
Moroccan Darija–French Code-Switching”** (N. Belaatik, S. Ouahabi, F. Elazzaby).

The study adapts Whisper-large-v3-turbo and Qwen3-ASR-1.7B with LoRA to conversational business speech that mixes
Moroccan Darija and French. Darija is written in Arabic script and French in Latin script. The public DODa corpus writes
French words in Arabic script, so its transcripts are first harmonised with a reviewed word list.

## What is in this repository

| Folder | Content |
|---|---|
| `pipeline/` | Scripts 00 to 12: corpus construction, harmonisation, split, training, evaluation, repetition guard, statistics. All settings are in `pipeline/config.py` |
| `data_prep/harmonize/` | Tools used to build and review the word list |
| `data/doda/` | DODa split identifiers, with the original and harmonised transcripts |
| `data/harmonize/` | Reviewed DODa word list with the convert, keep and defer decisions |
| `results/` | Aggregate results of every system, and the statistics quoted in the article |
| `docs/` | Model revisions, and the format of the private data sources |

## What can be reproduced

The business recordings contain commercially sensitive content and cannot be shared. The podcast recordings are not
redistributed either. This repository therefore separates two cases.

| Task | Possible with public data only |
|---|---|
| Rebuild the DODa part of corpora v7 and v7h, with the same split | Yes |
| Regenerate the harmonised transcripts from the word list | Yes |
| Train a general-speech model on DODa (run A without the podcast clips: 10,175 of 10,419 training clips) | Yes |
| Score any system on the 1,273 DODa test clips | Yes |
| Runs B, B25, B50, C, E and Q, and every business result | No, they need the private recordings |

Scripts 09 to 12 compute the business statistics and need the private predictions. Their outputs are in `results/`.

## Installation

Requirements: Linux, Python 3.10, an NVIDIA GPU and `ffmpeg`. The experiments ran on one GeForce RTX 3090 (24 GB).
Peak GPU memory was about 13 GB for Qwen3-ASR.

```bash
bash setup_env.sh            # creates .venv (Whisper, evaluation, statistics)
bash setup_env.sh --qwen     # also creates .venv-qwen (Qwen3-ASR and MoulSot)
source .venv/bin/activate
```

Two environments are needed because `qwen-asr` requires its own versions of PyTorch and Transformers.

## Quick start with the public data

```bash
cd pipeline

# 1. Download DODa and rebuild the public part of v7 (original) and v7h (harmonised)
python build_public_corpus.py

# 2. Train on general Darija (add --smoke for a check of a few minutes)
python 03_train.py --run A --seed 42 --corpus v7h

# 3. Score your model and the public systems on the DODa test clips, then build the tables
#    (MoulSot and Qwen3-ASR need .venv-qwen, without it they are skipped and listed in failures.json)
python 04_evaluate.py --corpus v7h --part test --final
python 05_analyze.py  --corpus v7h --part test
```

`--final` is required to score the test part, and each use is logged in `pipeline/data/<corpus>/test_access_log.jsonl`.

To regenerate the harmonised transcripts from the word list and compare them with the published ones:

```bash
python ../data_prep/harmonize/harmonize_doda.py apply
python 00_make_harmonized_corpus.py --src v7 --corpus v7h_check --only doda
python build_public_corpus.py --compare v7h_check
```

## Full experiment

`pipeline/run_article.sh` lists every command of the article in order. It needs the private sources described in
[docs/PRIVATE_DATA_FORMAT.md](docs/PRIVATE_DATA_FORMAT.md). The same file explains how to use the pipeline with your own
recordings.

| Script | Role |
|---|---|
| `01_build_corpus.py` | Gathers the validated clips of all sources and removes duplicates and unusable clips |
| `02_make_split.py` | Makes the speaker-disjoint split once and locks it with a hash |
| `00_make_harmonized_corpus.py` | Applies the word decisions (v7 → v7h) with the same clips and the same split |
| `03_train.py`, `03q_train_qwen.py` | LoRA training of Whisper and Qwen3-ASR, checkpoint selected on validation |
| `04_evaluate.py`, `qwen_worker.py` | Transcription of one part by every system, with latency |
| `05_analyze.py`, `06_compare_systems.py` | WER, CER, script-aware metrics (LER, SER), latency, system comparison |
| `07_repetition_guard.py` | Post-decoding repetition guard, with limits taken from the training transcripts |
| `08_error_analysis.py` | Spelling consistency, unseen words, repetition loops, error profiles, adapter rank |
| `09_article_numbers.py` | Confidence intervals, paired tests and Holm correction quoted in the article |
| `10_speaker_sensitivity.py` | Speaker-level analysis of the business test set |
| `11_equivalence.py` | Equivalence tests (TOST, ±2 WER points) |
| `12_fig_systems_means.py`, `fig_data_size.py` | Figures of the system comparison and of the data-size experiment |

## Runs and seeds

| Run | Base model | Training data | LoRA rank | Seeds |
|---|---|---|---|---|
| A | Whisper-large-v3-turbo | General | 32 | 42 |
| B | Whisper-large-v3-turbo | Business | 32 | 42, 123, 2026 |
| B25, B50 | Whisper-large-v3-turbo | 25% and 50% of the business data | 32 | 42, 123, 2026 |
| C | Whisper-large-v3-turbo | General + business | 32 | 42 (v7 only) |
| D | Whisper-large-v3-turbo | General + business | 8 | 42 (v7 only, stopped early, not evaluated) |
| E | Whisper-large-v3-turbo | General + business | 64 | 42, 123, 2026 |
| Q | Qwen3-ASR-1.7B | General + business | 64 | 42, 123, 2026 |

The split seed is 42. Each statistic uses its own seed, the CRC-32 of its name. Settings and validation history of every
run are in `results/training_runs.json`.

## Licence and citation

The code is released under the MIT licence (see `LICENSE`). The transcripts in `data/` are derived from the
[DODa audio dataset](https://huggingface.co/datasets/atlasia/DODa-audio-dataset), which is distributed under the MIT
licence. The models are subject to the licences of their authors. To cite this work, see `CITATION.cff`.
