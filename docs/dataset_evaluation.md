# Dataset Evaluation — Phase 1

Evaluation of four candidate public datasets from their official sources for a project requiring **(1) historical sales for demand forecasting**, **(2) price/promotion variation to estimate price elasticity**, and **(3) realistic stock/inventory context** suitable for a public GitHub repository.

| Criterion | FreshRetailNet-50K ✅ selected | M5 Forecasting – Accuracy | Online Retail II | Dominick's |
| --- | --- | --- | --- | --- |
| Official source | https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K | https://www.kaggle.com/competitions/m5-forecasting-accuracy/data | https://archive.ics.uci.edu/dataset/502/online+retail+ii | https://www.chicagobooth.edu/research/kilts/research-data/dominicks |
| License / terms | **CC BY 4.0** — permissive, attribution required | Kaggle Competition Rules (no unrestricted redistribution) | **CC BY 4.0** | Academic research only; Kilts Center acknowledgment required |
| Size | `train.parquet` 106,436,287 B (4.5M rows); `eval.parquet` 8,440,124 B (350k rows) | ~60 MB compressed archive; ~58k series × ~1,941 days | ~44 MB Excel workbook; ~1.07M transaction lines | Multi-year weekly store–product data (~1994–1998) |
| Time range | 2024-03-28 to 2024-06-25 (train, 90 days/series) + 2024-06-26 to 2024-07-02 (eval, 7 days) | 2011-01-29 to 2016-05-22 | 2009-12-01 to 2011-12-09 | 1994–1998 (weekly) |
| Key fields | `dt`, `city_id`, `store_id`, category hierarchy, `product_id`, `sale_amount`, `discount`, `activity_flag`, `holiday_flag`, `stock_hour6_22_cnt`, `hours_sale`/`hours_stock_status`, weather | `date`, `item_id`, `dept_id`, `cat_id`, `store_id`, `units`, `sell_price`, `event_name_1/2`, `event_type_1/2`, `snap_CA/TX/WI` | `InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, `Country` | Weekly store–product units, price, promotion, store and product attributes |
| Forecasting suitability | Strong: 50,000 complete daily store–product series | Strong: long daily history | Weak: transaction-level, needs aggregation and has many one-off SKUs | Strong: long weekly history |
| Price-elasticity suitability | Strong: daily discount multiplier varies on 51.53% of rows, promotional flags | Weak: `sell_price` mostly constant; promo events only | Moderate: `UnitPrice` varies (incl. returns/cancellations), but not a planned price ladder | Strong: weekly price and promotions |
| Stockout / censoring information | **Explicit**: hourly stockout count (`stock_hour6_22_cnt`) + hourly status lists | None | None | None |
| Missing fields to simulate | Absolute currency price, unit cost, warehouse stock, store capacity, salvage value | Unit cost, warehouse stock, capacity, salvage value | Store-level daily inventory, unit cost, capacity, salvage value | Warehouse stock, capacity, salvage value |
| GitHub safety (committed data) | Tiny derived sample (8,640 rows / ~1 MB) can be committed with attribution | Competition terms discourage committing source data | Could commit derived sample | Restricted terms; avoid committing source data |

## Recommendation

**FreshRetailNet-50K** is the primary dataset. It is the only candidate with daily store–product sales, real discount/promotion variation, and explicit stockout annotations under a permissive CC BY 4.0 license — exactly the combination needed for leakage-free forecasting, price-response estimation and stockout-aware price/inventory optimization in a public repository.

**Online Retail II** is used as the second-format dataset for upload-adapter tests and optional user analysis (transaction-level CSV/Excel rather than daily panel), confirming the app can ingest differently formatted retail data.

## Known limitations carried into later phases

- 90-day training window limits long-horizon seasonality estimation; holiday/activity flags and weather provide exogenous signal.
- `sale_amount` is normalized, not currency; `discount` is a multiplier, not an absolute shelf price. A synthetic reference `base_price_index = 1.0` is used for the price ladder.
- Sales are **censored by stockouts** (`stock_hour6_22_cnt > 0` on 44.27% of training rows; full-day stockouts on 4.04%). Observed zeros during stockouts do not represent zero demand; later phases must censor/weight or explicitly document this.
- `discount == 0` on 16,039 official rows is invalid and must be flagged/excluded from price-elasticity estimation.
- Unit cost, warehouse stock, store capacity and salvage value are **synthetic assumptions** (`configs/synthetic.yaml`); all reported profit and optimizer gains are simulated/expected, never realized.
