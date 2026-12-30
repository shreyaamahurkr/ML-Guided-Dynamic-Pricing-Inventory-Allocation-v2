# ML-Guided Dynamic Pricing & Inventory Allocation

A portfolio-grade, end-to-end **ML + Operations Research** project that turns historical store–product sales into **recommended prices and warehouse stock allocations per store**:

```text
past sales -> leakage-free demand forecast -> demand at each candidate price
          -> MILP optimizer -> recommended price + stock allocation per store
```

Built on [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) (Dingdong-Inc, **CC BY 4.0**), with a public Streamlit app, reproducible scripts, unit tests and GitHub Actions CI.

> **Honesty note:** FreshRetailNet-50K provides normalized sales, multiplicative discounts and stockout hours, but **not** currency prices, unit costs, warehouse stock or store capacities. Those economics are **synthetic, configurable assumptions** (`configs/synthetic.yaml`) clearly labeled in the data, code, app and docs. Every profit and lift number below is a **simulated / expected** decision-support figure, never a realized business outcome.

## Contents

- [Dataset & license](#dataset--license)
- [Project structure](#project-structure)
- [Quickstart](#quickstart)
- [Methodology](#methodology)
- [Measured results](#measured-results)
- [Streamlit app](#streamlit-app)
- [Tests & CI](#tests--ci)
- [Deployment](#deployment)
- [Limitations](#limitations)
- [Citation & license](#citation--license)

## Dataset & license

| | |
| --- | --- |
| Source | [FreshRetailNet-50K on Hugging Face](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) |
| License | CC BY 4.0 (attribution required) |
| Pinned revision | `c374e85975c82816c495acfa904cc55ab14a47d3` |
| Official files | `train.parquet` (4,500,000 rows, 106,436,287 B, 2024-03-28 → 2024-06-25) and `eval.parquet` (350,000 rows, 8,440,124 B, 2024-06-26 → 2024-07-02) |
| Granularity | Daily store–product panel (50,000 complete 90-day series), with `discount`, `activity_flag`, `holiday_flag`, `stock_hour6_22_cnt`, hourly sale/stock lists and weather |

Official comparison of M5, FreshRetailNet-50K, Online Retail II and Dominick's: [`docs/dataset_evaluation.md`](docs/dataset_evaluation.md). Data card, quality audit, derived-file details and attribution: [`docs/data_card.md`](docs/data_card.md).

**Why it fits:** it is the only evaluated dataset with daily store–product sales, real discount/promotion variation, and explicit stockout annotations under a permissive license suitable for a public repository. Online Retail II is also supported via a transaction-to-daily-panel adapter (used in tests and for differently formatted uploads).

**GitHub-safe data policy:** raw parquet files (~106 MB), the local ~1M-row subset and all local artifacts are **gitignored**. The only committed dataset is `data/demo/frn50k_demo_sample.csv` (~1.0 MB; 96 complete series × 90 days = 8,640 rows, 12 stores, 8 products), derived from CC BY 4.0 data with rows/columns subsetted and `unit_cost_synthetic` added.

## Project structure

```text
src/pricing_opt/
  config.py               # YAML config loading
  data/
    download.py           # official download + SHA-256 verification
    schema.py             # canonical aliases, mapping suggestions, data audit
    loader.py             # FRN / mapped panel / transaction adapters, synthetic costs
    prepare.py            # deterministic ~1M subset + GitHub-safe demo builder
  features.py             # leakage-free lag/rolling/calendar features
  elasticity.py           # two-way fixed-effects log-log elasticity + demand-at-price curve
  models.py               # seasonal naive / linear / LightGBM, backtests, quantiles, SHAP
  optimizer.py            # CBC MILP, baselines, constraint checks, sensitivity
app/
  streamlit_app.py        # About landing page
  pages/                  # 1_Data, 2_Train, 3_Forecast, 4_Optimize, 5_Performance
  state.py, ui.py         # per-session state, upload limits, privacy UI
scripts/                  # download_data, prepare_data, run_phase2, run_phase3, run_benchmark
configs/                  # data.yaml (pinned hashes), synthetic.yaml (assumptions)
docs/                     # dataset_evaluation.md, data_card.md, formulation.md
notebooks/                # 01_data_audit.ipynb, 02_forecast_optimize_demo.ipynb
tests/                    # data, ML/leakage, optimizer, Streamlit app tests
data/demo/                # tiny CC BY 4.0 derived demo CSV (tracked)
data/raw, data/processed  # local only, gitignored
artifacts/models/         # small pre-trained demo bundle (tracked)
artifacts/reports/        # local metrics/plots (mostly gitignored)
```

## Quickstart

Requires Python 3.11+.

```bash
python -m pip install -r requirements.txt

# 1. Download and verify official FreshRetailNet-50K parquet files (skips if already valid)
python scripts/download_data.py

# 2. Build the deterministic ~1M-row local subset + tiny GitHub-safe demo CSV
python scripts/prepare_data.py

# 3. Train and evaluate Phase 2 models on the demo sample (writes small demo bundle)
python scripts/run_phase2.py

# 4. Forecast + solve the MILP and verify constraints (writes demo CSVs + report)
python scripts/run_phase3.py

# Optional: full ~1M-row local benchmark (takes ~2 minutes on CPU)
python scripts/run_benchmark.py

# Run the app
streamlit run app/streamlit_app.py
```

The user-requested shortened ~1M-row dataset is generated locally at `data/processed/frn50k_train_1m.csv` (**999,990 rows**, 80.85 MB, without hourly list columns) and `data/processed/frn50k_train_1m.parquet` (16.05 MB), plus a matching 77,777-row eval subset. Both are gitignored to keep the repository GitHub-safe; regenerate anytime with `scripts/prepare_data.py`.

## Methodology

1. **Data & censoring.** `discount == 0` (invalid) is flagged `discount_valid = 0`. Full-day stockout rows (`stock_hour6_22_cnt >= 16`; 2.22% of the ~1M subset, 4.04% of full train) are marked `censored = 1` and excluded from training targets and primary evaluation because observed zeros hide latent demand.
2. **Leakage-free features.** Calendar terms, same-day planned price/promotion/weather, and per-series lags (1, 7, 14, 21) + rolling statistics shifted by ≥1 day. Series-level target means and category codes are fit on the training period only. A unit test perturbs the last target and asserts features are unchanged.
3. **Time-based evaluation.** Chronological train/validation/test split (70/15/15 by unique dates, no shuffle), plus 3 expanding rolling-origin backtest folds. Metrics: WAPE, RMSE, bias, MAE. Quantile LightGBM models produce P10/P50/P90.
4. **Price elasticity.** Two-way fixed-effects (store–product + date) log–log OLS on uncensored, valid-price rows, with cluster-robust SE and controls for promotion activity, holidays, weather and day-of-week. Demand at a candidate price uses $D_{s,w}(p)=D^{\text{base}}_{s,w}(p/p_{\text{ref}})^{\varepsilon}$.
5. **MILP.** Binary price-ladder choice per store + continuous sales and stock allocation variables maximize expected profit across low/medium/high scenarios (weights 0.25/0.50/0.25), subject to total warehouse stock, store capacity, one price per store, price bounds, max price change, minimum margin, sales ≤ demand and sales ≤ allocated stock, with salvage value on leftovers. Full derivation: [`docs/formulation.md`](docs/formulation.md). Solver: **CBC** (open source via OR-Tools).
6. **Comparisons & sensitivity.** Reference-price fixed + proportional allocation, best uniform fixed price + proportional allocation, and re-solves over warehouse stock, elasticity and salvage variations. All hard constraints are verified programmatically.

## Measured results

### Local ~1M-row benchmark (999,990 rows, 11,111 complete series, 894 stores, 116 products)

*Estimated elasticity:* **−0.6535** (95% CI −0.6683 to −0.6388; 965,072 uncensored rows used; 22,240 censored and 12,681 invalid-price rows excluded).

| Model | Backtest mean WAPE (uncensored) | Backtest RMSE | Holdout test WAPE | Holdout RMSE | Holdout bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seasonal naive (lag 7) | 0.6680 | 2.5948 | 0.4925 | 2.1775 | −0.4607 |
| Linear (Ridge) | 0.4381 | 1.7249 | — | — | — |
| **LightGBM** | **0.3044** | **1.1009** | **0.4619** | **1.8148** | −0.3701 |

### GitHub-safe demo sample (8,640 rows, 96 series)

*Estimated elasticity:* **−0.9033** (95% CI −1.0222 to −0.7844). Backtest mean WAPE: LightGBM 0.3139 vs linear 0.4037 vs seasonal naive 0.6218. Holdout test WAPE: LightGBM 0.4938 vs seasonal naive 0.4774 (honest mixed result on the final 13-day holdout; LightGBM has better RMSE 1.3446 vs 1.4135 and smaller bias −0.1806 vs −0.3946). Top SHAP drivers: `series_mean_sales`, `dow`, `product_code`, `sales_roll_mean_28`, `store_code`.

![Demo holdout actual vs forecast](artifacts/reports/phase2_actual_vs_forecast.png)

*Simulated optimization on 7-day demo forecasts* (product `215`, 12 stores, elasticity −0.9033, synthetic warehouse stock 307.39): MILP expected profit **98.67** vs reference-price fixed plan 74.06 (**+24.60 simulated**) and vs best uniform fixed price 98.67 (**+0.00** — expected here because store costs are constant per product and demand curves are homothetic; store-specific costs or tight capacity produce positive differentiation lift, as verified in `tests/test_optimizer.py`). All 11 hard-constraint checks passed; CBC solved in 0.006 s.

## Streamlit app

Run `streamlit run app/streamlit_app.py`. Pages: **About**, **Data**, **Train**, **Forecast**, **Optimize**, **Performance**.

- **Demo data** or **Use my data** (CSV / Excel / Parquet) with column mapping, quality checks and a downloadable template CSV.
- Editable planned price/promotion and optimization parameters (price ladder, scenario weights, margin, max price change, warehouse stock, capacity, salvage, elasticity).
- Downloadable forecast and recommendation CSVs, actual-vs-forecast plot, SHAP drivers and sensitivity charts.
- **Limits & privacy:** CPU only, ≤1 GB memory, upload capped at 25 MB / 200,000 rows, no training on startup, per-session data/model only (no shared cache), no permanent upload storage, and an explicit warning against confidential uploads. Invalid or infeasible inputs produce actionable error messages.

## Tests & CI

```bash
python -m ruff check src app scripts tests
python -m pytest -q
```

Tests cover official checksum verification, determinism of data preparation, schema/mapping validation, feature leakage, chronological splits, metrics math, elasticity, quantile forecasts, second differently formatted dataset (Online Retail II style transactions), MILP constraints/infeasibility/baselines/sensitivity, and an end-to-end Streamlit `AppTest` smoke run. GitHub Actions runs lint + pytest on Python 3.11 and 3.12.

## Deployment

**Live app:** [https://ml-guided-dynamic-pricing-v2.streamlit.app](https://ml-guided-dynamic-pricing-v2.streamlit.app) (Streamlit Community Cloud, deployed from `main`, entry point `app/streamlit_app.py`, Python 3.14, `requirements.txt`).

**GitHub repository:** [https://github.com/shreyaamahurkr/ML-Guided-Dynamic-Pricing-Inventory-Allocation-v2](https://github.com/shreyaamahurkr/ML-Guided-Dynamic-Pricing-Inventory-Allocation-v2)

Resource checks performed locally and on Cloud: CPU-only training on the 8,640-row demo completes in seconds; the demo bundle is 0.71 MB; tracked repository size is ~1.96 MB; uploads are capped at 25 MB / 200,000 rows and kept per-session.

## Limitations

- 90-day training window limits long-seasonality estimation; sales are normalized and discounts are multipliers, not currency prices.
- Stockouts censor demand: full-day stockouts are excluded, but partial-day censoring can still bias demand/elasticity downward.
- Counterfactual demand at candidate prices uses constant-elasticity scaling of quantile forecasts rather than retraining ML per price.
- `P10/P50/P90` scenarios are marginal quantiles, not joint scenarios with cross-store correlation.
- Unit cost, warehouse stock, capacity and salvage are **synthetic**; profit and lift are simulated estimates, not realized outcomes.

## Citation & license

If you use FreshRetailNet-50K, cite: Wang, Y., Gu, J., Long, L., Shen, L., Fu, Z., Zhou, X., & Jiang, X. (2025). *FreshRetailNet-50K: A Stockout-Annotated Censored Demand Dataset for Latent Demand Recovery and Forecasting in Fresh Retail.* arXiv:2505.16319. Dataset © Dingdong-Inc, CC BY 4.0.

Code in this repository is released under the [MIT License](LICENSE).
