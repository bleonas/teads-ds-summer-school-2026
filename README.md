# Multi-Task Funnel Prediction — Teads Data Science Summer School Paris 2026

Winning solution (highest AUC) for the grand challenge at the Teads Data Science Summer School 2026, by team **Signal** (Bleona Sejdini & Jonathan Duckes).

The task: given ~7 million rows of anonymized, hashed ad-interaction features, predict three funnel events for each impression — **view**, **click**, and **landing** (conversion) — while respecting the fact that they form a natural funnel (you can't click without viewing, can't land without clicking).

## Approach

### Data

- ~7M training rows, 43 anonymized/hashed categorical features (`fea01`–`fea43`), 3 binary labels (`label_view`, `label_click`, `label_landing`)
- No missing values
- Labels are imbalanced: ~51% view, ~26% click, ~21% landing
- Feature cardinalities range from single digits up to ~255K unique hashed values per column

### Preprocessing

- Rare category collapsing: for each feature, values appearing fewer than `MIN_FREQ=2` times in the training set are bucketed into a shared "unknown" index (0), keeping embedding tables from blowing up on one-off hash values
- Each feature is re-encoded to a contiguous integer index for embedding lookup

### Model — Multi-Task Embedding Network

A single Keras/TensorFlow model with:
- One learned embedding per feature, sized by cardinality (`min(50, max(4, cardinality^0.25 * 2))`) — small vocabularies get small embeddings, capped at 50 dimensions
- All 43 embeddings concatenated and passed through a shared deep stack: Dense(256) → Dense(128) → Dense(64), each with BatchNorm + Dropout(0.2)
- **Funnel-aware task heads**, chained to reflect the real funnel structure rather than treating the three labels as independent:
  - `view` head: predicts directly from the shared representation
  - `click` head: takes the shared representation **plus the view prediction** as input
  - `landing` head: takes the shared representation **plus both the view and click predictions** as input
- ~35.1M total parameters
- Trained with Adam (lr=1e-3), binary cross-entropy per task, `EarlyStopping` + `ReduceLROnPlateau` on validation loss, batch size 1024

### Post-processing — Funnel Clamp

Even with the chained heads, predicted probabilities aren't guaranteed to respect the funnel (e.g. `p(click) > p(view)` for a given row). A monotonic clamp is applied after inference:

```
p_click_clamped   = min(p_click, p_view)
p_landing_clamped = min(p_landing, p_click_clamped)
```

This enforces `p(landing) ≤ p(click) ≤ p(view)` per row, matching the real-world constraint that you can't land without clicking or click without viewing.

## Results (held-out validation, 2.1M rows)

| Task | AUC | Brier Score |
|---|---|---|
| View | 0.8468 | 0.1599 |
| Click | 0.8404 | 0.1343 |
| Landing | 0.8261 | 0.1274 |

The funnel clamp had a negligible effect on AUC (landing AUC improved by +0.00002), confirming the model's raw predictions were already close to funnel-consistent — the clamp mainly matters for making individual predictions logically coherent rather than for ranking performance.

**Conditional AUC** (how well each downstream task is predicted *given* the row already passed the previous funnel stage):
- Click | viewed: 0.7836
- Landing | clicked: 0.6038

The drop in conditional AUC at each funnel stage reflects a harder problem — once you're only looking at rows that already viewed (or already clicked), the remaining signal for what separates converters from non-converters is weaker.

## Tech Stack

- Python, Jupyter Notebook
- pandas, numpy — data handling
- TensorFlow / Keras — embedding + multi-task neural network
- scikit-learn — train/val split, AUC, Brier score, calibration curves
- seaborn / matplotlib — EDA and calibration plots

## Getting Started

### Prerequisites

- Python 3.9+
- Jupyter Notebook or JupyterLab

### Installation

```bash
pip install -r requirements.txt
```

### Data

The notebook expects two CSV files in the same directory, which are **not included** in this repo (competition data):
- `train.csv` — ~7M labeled training rows
- `test.csv` — unlabeled test set for final predictions (no header row; columns are `fea01`–`fea43`)

### Running

```bash
jupyter notebook funnel_prediction_mtl.ipynb
```

## Files

- `funnel_prediction_mtl.ipynb` — full pipeline: EDA, preprocessing, model definition, training, evaluation (AUC, Brier score, calibration curves, conditional AUC), and final test-set prediction/export
- `requirements.txt` — Python dependencies

## Team

**Signal** — Bleona Sejdini, Jonathan Duckes