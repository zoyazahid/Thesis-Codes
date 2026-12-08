# Human-AI Co-Regulation: Shared Emotional State Balancing with LLM Co-Pilots (revised thesis code)

Code for the revised MS Data Science thesis (University of Central Punjab).
It reproduces the results of the two pipelines described in the thesis, the final depression model
of Pipeline B, the leakage-free re-evaluation of Pipeline A, the comparison with the base papers and the
figures added in the revision.

```
thesis_code_v2/
├── pipeline_B/              Pipeline B: co-regulation lane (C1-C4) and depression features (C5)
├── pipeline_B_plus/         Final depression model of Pipeline B = (Ridge R + base-paper model H) / 2
│   └── hdsc/                hierarchical model modules from the base paper's public code (BSD-3)
├── pipeline_A_corrected/    Pipeline A design re-evaluated without leakage
├── figures/                 Figures 9-10 and the three diagrams (Graphviz sources + PNG)
└── results/                 aggregate results only (no session-level data)
```

## Data and licences

* **DAIC-WOZ** is distributed by the USC Institute for Creative Technologies under a research licence
  (https://dcapswoz.ict.usc.edu/). It may not be redistributed, so this repository contains no
  transcripts, labels or per-session predictions. The scripts read a private copy on the Hugging Face hub;
  set `HF_TOKEN` in the environment before running.
* **GoEmotions** (https://github.com/google-research/google-research/tree/master/goemotions) and
  **EmpatheticDialogues** (https://github.com/facebookresearch/EmpatheticDialogues) are public research datasets.
* `pipeline_B_plus/hdsc/` is taken unchanged from the public code of Milintsevich, Sirts and Dias (2023),
  *Towards automatic text-based estimation of depression through symptom prediction*, Brain Informatics 10:4,
  and keeps its BSD-3 licence.

## How to run

### 1. Pipeline B
See `pipeline_B/README.md` (steps 00-14). The CPU steps reproduce the thesis numbers exactly with the
cached session features in `pipeline_B/data_cache/`.

### 2. Final depression model of Pipeline B (run inside `pipeline_B_plus/`)

| Step | Command | Output | Thesis |
|---|---|---|---|
| 1 | `python fetch_transcripts.py` | AVEC 2017 split files and transcripts in `data/` | 3.14.6 |
| 2 | `python prep_and_cache.py` | frozen encoder states in `cache/` (participant-only and with-interviewer) | 3.14.6 |
| 3 | `OUT_SUFFIX=_preds python train_eval.py --variant participant_only --freeze_all` | base-paper model H, 5 seeds | Table 33 |
| 4 | `python ridge_preds.py` | Ridge model R (Pipeline B) predictions | Table 33 |
| 5 | `python combine_bplus.py` | R, H and the final model on development and test | Table 33 |
| 6 | `python bootstrap_bplus.py` | paired bootstrap intervals of (final − R) and (final − H) | 4.1.5 |
| 7 | `python cv5_bplus.py` then `python summarize_cv5.py` | participant-level 5-fold check | Table 34 |
| optional | `python make_turns.py` then `python train_eval_full_gpu.py --variant participant_only` | faithful GPU run (layer 5 fine-tuned) | – |
| optional | `python edaic_external.py --edaic_dir <licensed E-DAIC copy>` | external test on E-DAIC sessions 600-718 | future work |

The rules of the final model and of the 5-fold check were written before the results
(`PREREGISTRATION.md`, `PREREGISTRATION_5fold.md`).
`train_eval.py` runs on a CPU (about 30 minutes per seed); with `--variant with_ellie` it reproduces the
base-paper setting that also reads the interviewer's questions.

### 3. Pipeline A, corrected (run from the repository root)
`python pipeline_A_corrected/pipelineA_corrected_cv.py` – emotion + facial AU features, SMOTE inside the
training folds, soft-voting ensemble, all 189 sessions (Table 36).

### 4. Figures
* `python figures/make_bplus_figures.py` – Figures 9 and 10 (needs the outputs of `pipeline_B_plus/`).
* `dot -Tpng figures/diagrams/flowchart.dot -o flowchart.png` (same for `pipelineA.dot` and
  `pipelineB_architecture.dot`) – Figures 1-3.

## Main results (official test split unless stated)

| Model | F1 | Macro-F1 | MAE |
|---|---|---|---|
| Base paper as published (with interviewer text) | – | 0.739 | 3.78 |
| Base paper re-run, participant text only (5 seeds) | 0.585 | 0.705 | 3.64 |
| Pipeline B Ridge (R) | 0.560 | 0.700 | 3.54 |
| **Pipeline B final model = (R + H) / 2** (5 seeds) | **0.631** | **0.745** | **3.44** |
| Pipeline B final model, participant-level 5-fold CV (186 sessions) | 0.509 | 0.680 | 3.89 |
| R, participant-level 5-fold CV (186 sessions) | 0.523 | 0.687 | 3.61 |
| Pipeline A design, corrected, 5-fold CV (189 sessions) | 0.404 | 0.596 | – |

The gain of the final model over R on the official split is small and does not hold in the 5-fold check, so the thesis
reports it as exploratory. Exact numbers are in `results/`.
