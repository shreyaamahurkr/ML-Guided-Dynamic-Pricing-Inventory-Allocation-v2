# Mathematical Formulation — MILP for Price & Stock Allocation

## Pipeline position

1. Historical store–product daily sales → quantile forecasts `P10 / P50 / P90` for each store and horizon day (Phase 2).
2. Two-way fixed-effects log–log regression estimates own-price elasticity `ε < 0` on uncensored sales, controlling for promotion activity, holidays, weather and day-of-week.
3. Demand at each candidate price is obtained by scaling the baseline quantile forecasts with a constant-elasticity curve:

$$
D_{s,w}(p) = D^{\text{base}}_{s,w} \left(\frac{p}{p_{\text{ref}}}\right)^{\varepsilon}, \qquad w \in \{\text{low}, \text{medium}, \text{high}\}
$$

where `D_base_{s,low}`, `D_base_{s,medium}`, `D_base_{s,high}` are horizon-summed `P10`, `P50`, `P90` forecasts at the reference price `p_ref` (median observed effective price). `D` is clipped at zero.

4. The MILP below selects **one price from a discrete ladder** for each store of a chosen product and allocates **limited warehouse stock** across stores to maximize expected profit.

## Sets and parameters

| Symbol | Meaning |
| --- | --- |
| $s \in S$ | Stores selling the chosen product |
| $k \in K_s$ | Feasible candidate prices (price ladder filtered by bounds, max price change, min margin) |
| $w \in W = \{\text{low}, \text{medium}, \text{high}\}$ | Demand scenarios |
| $p_k$ | Candidate price index $k$ |
| $p_{\text{ref}}$ | Reference price index (median observed effective price) |
| $\varepsilon \le 0$ | Estimated own-price elasticity |
| $c_s$ | Unit cost for store $s$ (**synthetic** `unit_cost_synthetic` unless supplied) |
| $v_s$ | Salvage value per unsold unit at store $s$, $v_s = \rho\, c_s$ (**synthetic**, default $\rho = 0.40$) |
| $D_{s,w,k}$ | Scenario demand at store $s$ under price $p_k$ |
| $H$ | Total warehouse stock available for the product (**synthetic**, default $1.10 \sum_s D_{s,\text{medium}}$) |
| $U_s$ | Store $s$ display/storage capacity (**synthetic**, default $1.50\, D_{s,\text{high}}$) |
| $\pi_w$ | Scenario weight ($\pi_{\text{low}} = 0.25$, $\pi_{\text{medium}} = 0.50$, $\pi_{\text{high}} = 0.25$, renormalized to sum to 1) |
| $\underline{m}$ | Minimum gross margin, default $0.10$ |
| $\delta$ | Maximum allowed relative price change from $p_{\text{ref}}$, default $0.15$ |

## Decision variables

| Variable | Type | Meaning |
| --- | --- | --- |
| $x_{s,k}$ | binary | 1 if store $s$ chooses price $p_k$, else 0 |
| $a_s \ge 0$ | continuous | Warehouse units allocated to store $s$ |
| $q_{s,k,w} \ge 0$ | continuous | Units sold at store $s$, scenario $w$, if price $p_k$ is chosen |

The price-linked sales variables $q_{s,k,w}$ avoid any bilinear product $x_{s,k}\cdot q_{s,w}$, keeping the model a **linear** MILP that CBC (open source) solves exactly.

## Objective

Maximize expected profit across scenarios, where leftover allocated stock is valued at salvage $v_s$:

$$
\max \;
\sum_{w\in W} \pi_w
\sum_{s\in S}
\left[
\sum_{k\in K_s} (p_k - c_s)\, q_{s,k,w}
+ v_s \left(a_s - \sum_{k\in K_s} q_{s,k,w}\right)
\right]
$$

Equivalently, with $v_s$ applied to allocation once (because $\sum_w \pi_w = 1$):

$$
\max \;
\sum_{s\in S} v_s a_s
+ \sum_{w\in W}\pi_w \sum_{s\in S}\sum_{k\in K_s} (p_k - c_s - v_s)\, q_{s,k,w}
$$

## Constraints

1. **Exactly one price per store:**
   $$\sum_{k\in K_s} x_{s,k} = 1 \quad \forall s\in S$$

2. **Sales cannot exceed demand at the chosen price:**
   $$q_{s,k,w} \le D_{s,w,k}\, x_{s,k} \quad \forall s,k,w$$
   (when $x_{s,k}=0$, this forces $q_{s,k,w}=0$; when $x_{s,k}=1$, sales are capped by scenario demand.)

3. **Sales cannot exceed allocated stock:**
   $$\sum_{k\in K_s} q_{s,k,w} \le a_s \quad \forall s,w$$

4. **Total warehouse stock limit:**
   $$\sum_{s\in S} a_s \le H$$

5. **Store capacity:**
   $$0 \le a_s \le U_s \quad \forall s\in S$$

6. **Price bounds / max price change / min margin (enforced when building $K_s$):**
   $$p_k \in \left[p_{\text{ref}}(1-\delta),\; p_{\text{ref}}(1+\delta)\right],
   \qquad
   \frac{p_k - c_s}{p_k} \ge \underline{m}$$

If $K_s = \varnothing$ for any store, the optimizer returns a clear infeasibility message rather than a misleading solution.

## Solvers and reproducibility

- Default backend: **CBC** bundled with OR-Tools (`ortools.linear_solver.pywraplp`), open source, single-threaded for deterministic results. SCIP is also available if selected explicitly.
- All quantities are in **normalized price-index / demand units**, not currency, because FreshRetailNet-50K reports normalized `sale_amount` and multiplicative `discount`.

## Baselines (simulated comparisons)

- **Reference-price fixed + proportional allocation:** every store keeps $p_{\text{ref}}$, warehouse stock is split in proportion to $D_{s,\text{medium}}$ (capped by store capacity, remainder redistributed).
- **Best fixed price + proportional allocation:** same allocation rule, but the uniform ladder price maximizing expected profit is chosen with hindsight under the same scenario model — a strict benchmark for any price-differentiation claim.
- Expected profit lift is reported against **both** baselines. Under homothetic demand $D_s(p) = a_s p^\varepsilon$ with identical store costs and no binding capacity, the uniform best fixed price is theoretically optimal, so a near-zero lift versus the best fixed-price baseline is expected; differentiation becomes valuable when store costs, capacities or price-response slopes differ.

## Sensitivity analysis

The app and `scripts/run_phase3.py` re-solve the MILP under variations of:

- warehouse stock multiplier (`0.3x`, `0.7x`, `1.0x`, `1.4x` of the synthetic baseline),
- elasticity multiplier (`0.7x`, `1.0x`, `1.3x`),
- salvage ratio (`0%`, `40%` of synthetic unit cost),

reporting expected profit, stock used, mean price and expected service level.

## Caveats

- Demand at each price is a **structural constant-elasticity approximation** applied to quantile forecasts; it does not re-train the ML model per counterfactual price.
- $P10/P50/P90$ are treated as low/medium/high demand scenarios with stated weights; they are calibrated quantiles of the forecast distribution, not joint scenarios with correlation across stores.
- Stockouts censor historical sales; censored rows are excluded from elasticity and model training, but residual partial-day censoring can bias estimates downward.
- **All operational stock, capacity, cost and salvage parameters are synthetic assumptions** (`configs/synthetic.yaml`). Expected profit and lift are simulated decision-support figures, not realized business results.
