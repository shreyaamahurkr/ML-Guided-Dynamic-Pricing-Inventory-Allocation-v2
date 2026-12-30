# Data Card — FreshRetailNet-50K and Derived Files

## Primary source: FreshRetailNet-50K

- **Official source:** https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K
- **Revision (pinned):** `c374e85975c82816c495acfa904cc55ab14a47d3`
- **License:** CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)
- **Citation:** Wang, Y., Gu, J., Long, L., Shen, L., Fu, Z., Zhou, X., & Jiang, X. (2025). *FreshRetailNet-50K: A Stockout-Annotated Censored Demand Dataset for Latent Demand Recovery and Forecasting in Fresh Retail.* arXiv:2505.16319.
- **Files verified by SHA-256:**
  - `data/train.parquet` — 106,436,287 bytes, SHA-256 `6706832db892bbae4969c19d87e07975d2543d2ba7d7d4756360654785de5a3d`, 4,500,000 rows, 2024-03-28 to 2024-06-25.
  - `data/eval.parquet` — 8,440,124 bytes, SHA-256 `1b118840664280c6b88bffc84c80ee1f54c05d911e354b7599e5da10995e960e`, 350,000 rows, 2024-06-26 to 2024-07-02.
- **Granularity:** One row per `(store_id, product_id, dt)` (daily store–product panel). 50,000 complete 90-day training series and the matching 7-day evaluation window.

### Fields used

| Field | Meaning / role |
| --- | --- |
| `city_id`, `store_id`, `management_group_id` | Store hierarchy |
| `first_category_id`, `second_category_id`, `third_category_id`, `product_id` | Product hierarchy |
| `dt` | Calendar date |
| `sale_amount` | Realized normalized daily sales quantity (not currency) |
| `hours_sale`, `hours_stock_status` | Hourly lists of sales and stock status (raw parquet only; dropped in flat CSVs) |
| `stock_hour6_22_cnt` | Number of hours 06:00–22:00 without stock (stockout intensity) |
| `discount` | Multiplicative discount factor applied that day (`< 1` = discounted); **not** an absolute shelf price |
| `holiday_flag`, `activity_flag` | Holiday and promotional activity indicators |
| `precpt`, `avg_temperature`, `avg_humidity`, `avg_wind_level` | Weather covariates |

### Observed data quality (official train file)

- No duplicate `(store_id, product_id, dt)` keys; no nulls in the inspected columns.
- `sale_amount == 0` on 4.46% of rows; `stock_hour6_22_cnt > 0` on 44.27% of rows; full-day stockout (`>= 16` hours) on 4.04% of rows.
- `discount < 1` on 51.53% of rows; `discount == 0` occurs on 16,039 rows and is **invalid** (treated explicitly as missing/unknown rather than a 100% discount); no `discount > 1`.

### Why this dataset

It is the only evaluated source that simultaneously offers (a) repeated daily store–product sales, (b) daily discount/promotion variation needed to estimate price response, (c) explicit stockout annotations needed to censor/handle hidden demand, and (d) an unambiguous permissive license (CC BY 4.0) suitable for a public repository.

### Alternatives evaluated (not primary)

| Dataset | Source | License / terms | Size / time | Fields | Why not primary |
| --- | --- | --- | --- | --- | --- |
| M5 Forecasting – Accuracy | https://www.kaggle.com/competitions/m5-forecasting-accuracy/data | Kaggle Competition Rules (not open redistributable) | ~60 MB compressed; 2011-01-29 to 2016-05-22 | Daily unit sales, item/store/dept/cat, sell price, promotional `event_*` | Sell price nearly constant; no stockout labels; competition terms restrict redistribution |
| Online Retail II | https://archive.ics.uci.edu/dataset/502/online+retail+ii | CC BY 4.0 | ~44 MB Excel; 2009-12-01 to 2011-12-09 | Invoice-level transactions: StockCode, Quantity, UnitPrice, CustomerID, Country | Not a daily store–product panel; no store inventory or stockouts. Used as second-format adapter for tests/optional upload |
| Dominick's | https://www.chicagobooth.edu/research/kilts/research-data/dominicks | Academic research only; Kilts Center acknowledgment | Multi-year weekly store–product data (1994–1998) | Weekly units, price, promotion, store/category | Restricted to non-commercial academic use; not suitable for public MIT-licensed code demo |

## Derived local benchmark (~1M rows, gitignored)

Built reproducibly by `scripts/prepare_data.py` from the verified official files using deterministic scoring that prefers complete 90-day series with discount variation, stockout signal, sales presence and multi-store products:

- `data/processed/frn50k_train_1m.parquet` — 11,111 complete series × 90 days = **999,990 rows** (16.05 MB).
- `data/processed/frn50k_train_1m.csv` — same rows without hourly list columns (`hours_sale`, `hours_stock_status`), **80.85 MB**.
- `data/processed/frn50k_eval_subset.parquet` / `.csv` — matching 7-day eval window, 77,777 rows.
- Audit: 0 duplicate keys, 0 nulls, 90 distinct dates (2024-03-28 to 2024-06-25), 894 stores, 116 products, mean `sale_amount` 1.4223, 85.46% rows with `discount < 1`, 50.78% rows with any stockout hours, 12,681 rows with `discount == 0` (flagged `discount_valid = 0`).
- Added derived columns: `base_price_index = 1.0` (synthetic reference index), `promo_flag`, `discount_valid`.

These files are **local only** and ignored by `.gitignore` because of GitHub's file-size warning (>50 MiB) and hard limit (100 MiB).

## Derived GitHub-safe demo sample (tracked)

`data/demo/frn50k_demo_sample.csv` — 8,640 rows (96 complete series × 90 days; 12 stores, 8 products), ~1.0 MB. Derived from the CC BY 4.0 source with no hourly list columns. Includes an explicitly named **synthetic** column `unit_cost_synthetic` (constant per product, drawn from a seeded uniform ratio 0.55–0.80 of `base_price_index`) and `synthetic_note = unit_cost_synthetic_for_demo`.

**Attribution / changes:** Derived from FreshRetailNet-50K (Dingdong-Inc, CC BY 4.0); subsetted rows and columns, added synthetic unit cost and derived flags. Real sales remain normalized and censored by stockouts.

## Synthetic assumptions (never treat as observed data)

Configured in `configs/synthetic.yaml`:

- `base_price_index = 1.0`: normalized reference shelf-price index; FRN supplies discount multipliers, not currency prices.
- `unit_cost_synthetic`: 0.55–0.80 × base price index; constant per product in the demo sample.
- `synthetic_salvage_ratio_of_cost = 0.40`.
- `synthetic_warehouse_stock_multiplier = 1.10` × total P50 demand across selected stores.
- `synthetic_capacity_multiplier = 1.50` × per-store P90 demand.
- Scenario weights: low 0.25, medium 0.50, high 0.25. Max price change 15%; min margin 10%.

All simulated profit, revenue and optimizer lift figures are **expected/simulated under these assumptions**, not realized business outcomes.
