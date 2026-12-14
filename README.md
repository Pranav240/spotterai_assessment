# Freight Rate Prediction

Predicts `posted_rate` for 12,000 Nov–Dec 2025 loads from 48,000 labelled Jan–Oct 2025 loads.

**Result:** 2-month-ahead backtest MAPE is **1.15% / 2.28% / 1.35%** on three time-based folds. A $/mile baseline gets 6.1% / 4.0% / 3.8%. Full details are in [reports/Freight_Rate_Report.pdf](reports/Freight_Rate_Report.pdf) ([docx](reports/Freight_Rate_Report.docx)).

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Put the provided files in `data/`:

```
data/train_test.csv
data/validation.csv
data/validation_predictions_template.csv
data/december_chart_inputs.csv
```

## Run

```bash
python scripts/validate.py        # time-based backtests        -> reports/backtest_results.csv  (~8 min)
python scripts/train_predict.py   # final model + predictions   -> validation_predictions.csv, data/december_chart_inputs.csv  (~5 min)
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python scripts/compare_nn.py      # neural-net comparison (optional, ~15 min)
python scripts/compare_sota.py --tabm   # CatBoost / TabM comparison (optional, needs requirements-research.txt, ~25 min)
python scripts/eda.py             # report figures (optional)
python scripts/build_report.py    # report docx (optional)
```

## Approach

| Step | What | Where |
|---|---|---|
| Cleaning | Fixes `abs()` for negative weights, imputes missing weights (equipment median) and missing `market_index` (same-date mean), and fills the December rows' missing features | `freight/data.py` |
| Label outliers | Out-of-fold LightGBM screen drops the 1.4% of labels scaled ×2–5 or ×0.2–0.5 | `freight/model.py::find_label_outliers` |
| Features | Distance, equipment, weight, lane coordinates, circuity and direction. No city IDs, because 8 validation cities are new. Also a quarter-end ramp and a time trend | `freight/features.py` |
| Model | **Hybrid.** A linear part (log market_index, quarter-end ramp, trend) extrapolates past October. A LightGBM part (lane/weight/equipment) captures nonlinear structure. Fitted by backfitting; 4 variants × 3 seeds, averaged in log space | `freight/model.py` |
| Validation | Rolling-origin backtests, 2 months ahead (May–Jun, Jul–Aug, Sep–Oct), plus an unseen-city holdout | `scripts/validate.py` |

### Why hybrid
Rates have a weekly market cycle, a roughly 4% climb over the last 4 weeks of each quarter, and an upward trend of about 1.8% per 100 days. Tree models can't extrapolate the trend into Nov–Dec, so a pure GBM showed a consistent −1.5 to −3% bias out of time. Putting those terms in a linear component removed most of that error.

### Backtest (MAPE on clean labels)

| Model | May–Jun | Jul–Aug | Sep–Oct | Sep–Oct unseen cities |
|---|---|---|---|---|
| Baseline: median $/mile by equipment × distance | 6.14% | 3.97% | 3.82% | 4.12% |
| LightGBM only | 1.64% | 3.64% | 3.27% | 3.32% |
| LightGBM + calendar + time index | 2.12% | 3.18% | 1.92% | 1.95% |
| Neural net (MLP), all features incl. trend | 9.60% | 16.57% | 1.44% | 1.62% |
| Neural net (MLP), no trend term | 3.29% | 3.75% | 1.61% | 1.84% |
| Hybrid (single) | 1.57% | 2.36% | 1.39% | 1.54% |
| **Final hybrid ensemble** | **1.15%** | **2.28%** | **1.35%** | **1.51%** |

The noise floor is about 1.3% MAPE. The neural net (`scripts/compare_nn.py`) nearly matches on Sep–Oct, but its trend extrapolation is unstable on the other folds, so the hybrid was kept. Recent state-of-the-art learners were also tested inside the same hybrid (`scripts/compare_sota.py`; TabArena NeurIPS 2025, TabM ICLR 2025). CatBoost averaged 1.66% across the three folds, TabM scored 1.41% on Sep–Oct, and adding CatBoost to the ensemble moved the mean by 0.003 points. The error is at the noise floor, so the model was kept. Without label cleaning, an L2-loss model doubles the error (2.93% on Sep–Oct).

## Layout

```
freight/        data cleaning, features, models
scripts/        validate.py, train_predict.py, eda.py, build_report.py
reports/        backtest results, model summary, figures, report
score.py        provided scorer (unchanged)
validation_predictions.csv   final submission (load_id,predicted_rate)
```
