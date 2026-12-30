"""Mixed-integer linear program for price selection and warehouse stock allocation.

The solver chooses one price-ladder price per store for a single product and
allocates limited warehouse stock across stores to maximize expected profit over
low / medium / high demand scenarios built from quantile forecasts. See
``docs/formulation.md`` for the full mathematical statement.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from ortools.linear_solver import pywraplp

from pricing_opt.config import load_config
from pricing_opt.elasticity import demand_at_price

SCENARIOS = ("low", "medium", "high")
QUANTILE_COLUMN = {"low": "p10", "medium": "p50", "high": "p90"}


@dataclass
class OptimizationInputs:
    product_id: str
    base_demand: pd.DataFrame  # index store_id, columns low/medium/high
    unit_cost: pd.Series  # index store_id
    reference_price: float
    price_ladder: list[float]
    warehouse_stock: float
    capacity: pd.Series  # index store_id
    salvage_value: pd.Series  # index store_id
    elasticity: float
    scenario_weights: dict[str, float]
    min_margin: float
    max_price_change: float
    solver_backend: str = "CBC"


def prepare_inputs(
    forecast: pd.DataFrame,
    *,
    product_id: str | None = None,
    price_ladder: list[float] | None = None,
    reference_price: float | None = None,
    elasticity: float = -1.0,
    scenario_weights: dict[str, float] | None = None,
    min_margin: float | None = None,
    max_price_change: float | None = None,
    warehouse_stock: float | None = None,
    capacity_multiplier: float | None = None,
    warehouse_multiplier: float | None = None,
    salvage_ratio: float | None = None,
    solver_backend: str = "CBC",
) -> OptimizationInputs:
    """Aggregate a horizon forecast into MILP parameters with synthetic defaults."""
    cfg = load_config("synthetic")["planning_defaults"]
    price_cfg = load_config("synthetic")["price_and_cost"]
    df = forecast.copy()
    if product_id is None:
        counts = df.groupby("product_id")["store_id"].nunique().sort_values(ascending=False)
        product_id = str(counts.index[0])
    df = df.loc[df["product_id"].astype(str) == str(product_id)].copy()
    if df.empty:
        raise ValueError(f"Product {product_id} not found in the forecast")

    base_demand = df.groupby("store_id")[["p10", "p50", "p90"]].sum()
    base_demand.columns = list(SCENARIOS)
    base_demand = base_demand.rename_axis(index="store_id")
    if (base_demand[["low", "medium", "high"]] < 0).any().any():
        raise ValueError("Forecast contains negative demand quantiles")

    ref = float(reference_price) if reference_price is not None else float(
        df["effective_price"].median() if "effective_price" in df.columns else 1.0
    )
    if ref <= 0:
        raise ValueError("reference_price must be positive")

    unit_cost = (
        df.groupby("store_id")["unit_cost_synthetic"].median()
        if "unit_cost_synthetic" in df.columns
        else pd.Series(dtype=float)
    )
    fallback_cost = float(price_cfg["synthetic_unit_cost_ratio_min"]) * ref + (
        float(price_cfg["synthetic_unit_cost_ratio_max"])
        - float(price_cfg["synthetic_unit_cost_ratio_min"])
    ) * ref / 2
    unit_cost = unit_cost.reindex(base_demand.index).fillna(fallback_cost).astype(float)
    if (unit_cost <= 0).any():
        raise ValueError("Unit cost must be positive for every store")

    weights = scenario_weights or cfg["scenario_weights"]
    if set(weights) != set(SCENARIOS) or any(w < 0 for w in weights.values()):
        raise ValueError("scenario_weights must contain non-negative low, medium, high")
    if sum(weights.values()) <= 0:
        raise ValueError("scenario_weights must sum to a positive number")
    weights = {k: float(weights[k]) / sum(weights.values()) for k in SCENARIOS}

    margin = float(cfg["min_margin"] if min_margin is None else min_margin)
    max_change = float(cfg["max_price_change"] if max_price_change is None else max_price_change)
    if not (0.0 <= margin < 1.0):
        raise ValueError("min_margin must be in [0, 1)")
    if max_change <= 0:
        raise ValueError("max_price_change must be positive")

    min_allowed = unit_cost / (1.0 - margin)
    price_min = max(ref * (1.0 - max_change), float(min_allowed.max()))
    price_max = ref * (1.0 + max_change)
    if price_ladder is None:
        price_ladder = [0.85, 0.90, 0.95, 1.00, 1.05, 1.10]
    ladder = sorted({round(float(ref * m), 6) for m in price_ladder if m > 0})
    ladder = [p for p in ladder if price_min - 1e-9 <= p <= price_max + 1e-9]
    if not ladder:
        raise ValueError(
            "No candidate price satisfies price bounds, max_price_change and min_margin. "
            "Widen the price ladder, increase max_price_change, or lower min_margin."
        )

    # Store-specific feasible ladder: every store must satisfy its own margin floor.
    feasible_by_store = {
        store: [p for p in ladder if p >= float(min_allowed[store]) - 1e-9]
        for store in base_demand.index
    }
    empty = [s for s, prices in feasible_by_store.items() if not prices]
    if empty:
        raise ValueError(
            f"No feasible price for {len(empty)} store(s) given min_margin={margin:.2f} "
            f"and unit costs; e.g. store {empty[0]} needs price >= {min_allowed[empty[0]]:.3f}. "
            "Lower min_margin or widen the price ladder."
        )

    cap_mult = float(
        cfg["synthetic_capacity_multiplier"] if capacity_multiplier is None else capacity_multiplier
    )
    wh_mult = float(
        cfg["synthetic_warehouse_stock_multiplier"]
        if warehouse_multiplier is None
        else warehouse_multiplier
    )
    salv_ratio = float(
        price_cfg["synthetic_salvage_ratio_of_cost"] if salvage_ratio is None else salvage_ratio
    )
    capacity = (base_demand["high"] * cap_mult).clip(lower=0.01)
    stock = (
        float(warehouse_stock)
        if warehouse_stock is not None
        else float(base_demand["medium"].sum() * wh_mult)
    )
    if stock <= 0:
        raise ValueError("warehouse_stock must be positive")
    salvage = unit_cost * salv_ratio

    return OptimizationInputs(
        product_id=str(product_id),
        base_demand=base_demand,
        unit_cost=unit_cost,
        reference_price=ref,
        price_ladder=ladder,
        warehouse_stock=stock,
        capacity=capacity,
        salvage_value=salvage,
        elasticity=float(elasticity),
        scenario_weights=weights,
        min_margin=margin,
        max_price_change=max_change,
        solver_backend=solver_backend,
    )


def scenario_demand(inputs: OptimizationInputs) -> dict[str, pd.DataFrame]:
    """Demand at each (store, candidate price, scenario) under constant elasticity."""
    out: dict[str, pd.DataFrame] = {}
    for scenario in SCENARIOS:
        base = inputs.base_demand[scenario].to_numpy(dtype=float)
        matrix = np.vstack(
            [
                demand_at_price(base, price, inputs.reference_price, inputs.elasticity)
                for price in inputs.price_ladder
            ]
        ).T  # shape (n_stores, n_prices)
        out[scenario] = pd.DataFrame(
            matrix, index=inputs.base_demand.index, columns=inputs.price_ladder
        )
    return out


def _solve_milp(
    inputs: OptimizationInputs,
    demand: dict[str, pd.DataFrame],
) -> tuple[dict[str, Any], pd.DataFrame | None]:
    solver = pywraplp.Solver.CreateSolver(inputs.solver_backend)
    if solver is None:
        raise ValueError(f"Solver backend {inputs.solver_backend} is unavailable")

    stores = list(inputs.base_demand.index)
    ladder = inputs.price_ladder
    x: dict[tuple[str, float], Any] = {}
    for store in stores:
        min_allowed = float(inputs.unit_cost[store]) / (1.0 - inputs.min_margin)
        for price in ladder:
            if price >= min_allowed - 1e-9:
                x[(store, price)] = solver.BoolVar(f"x_{store}_{price}")
        if not any((store, price) in x for price in ladder):
            return {"status": "INFEASIBLE", "message": f"No feasible price for store {store}"}, None

    allocation = {store: solver.NumVar(0.0, float(inputs.capacity[store]), f"a_{store}") for store in stores}
    solver.Add(sum(allocation.values()) <= inputs.warehouse_stock, "warehouse_stock")
    for store in stores:
        solver.Add(sum(x[(store, p)] for p in ladder if (store, p) in x) == 1, f"one_price_{store}")

    sales: dict[tuple[str, float, str], Any] = {}
    for store in stores:
        for price in ladder:
            if (store, price) not in x:
                continue
            for scenario in SCENARIOS:
                var = solver.NumVar(
                    0.0,
                    float(demand[scenario].loc[store, price]),
                    f"q_{store}_{price}_{scenario}",
                )
                solver.Add(var <= float(demand[scenario].loc[store, price]) * x[(store, price)])
                sales[(store, price, scenario)] = var
        for scenario in SCENARIOS:
            solver.Add(
                sum(
                    sales[(store, p, scenario)]
                    for p in ladder
                    if (store, p, scenario) in sales
                )
                <= allocation[store],
                f"sales_le_stock_{store}_{scenario}",
            )

    objective = solver.Objective()
    for store in stores:
        # Expected salvage on leftover stock: weights sum to 1.
        objective.SetCoefficient(allocation[store], float(inputs.salvage_value[store]))
    for scenario in SCENARIOS:
        weight = inputs.scenario_weights[scenario]
        for store in stores:
            for price in ladder:
                key = (store, price, scenario)
                if key in sales:
                    coefficient = weight * (
                        price - float(inputs.unit_cost[store]) - float(inputs.salvage_value[store])
                    )
                    objective.SetCoefficient(sales[key], coefficient)
    objective.SetMaximization()

    solve_start = time.perf_counter()
    status_code = solver.Solve()
    elapsed = time.perf_counter() - solve_start
    status_map = {
        pywraplp.Solver.OPTIMAL: "OPTIMAL",
        pywraplp.Solver.FEASIBLE: "FEASIBLE",
        pywraplp.Solver.INFEASIBLE: "INFEASIBLE",
        pywraplp.Solver.UNBOUNDED: "UNBOUNDED",
    }
    status = status_map.get(status_code, f"UNKNOWN_{status_code}")
    if status not in ("OPTIMAL", "FEASIBLE"):
        return {
            "status": status,
            "message": "No feasible solution; check warehouse_stock, capacity, min_margin and price ladder.",
        }, None

    rows = []
    for store in stores:
        chosen = next(
            p for p in ladder if (store, p) in x and x[(store, p)].solution_value() > 0.5
        )
        alloc = float(allocation[store].solution_value())
        cost = float(inputs.unit_cost[store])
        salvage = float(inputs.salvage_value[store])
        by_scenario = {
            sc: float(sales[(store, chosen, sc)].solution_value()) for sc in SCENARIOS
        }
        expected_sales = sum(inputs.scenario_weights[sc] * by_scenario[sc] for sc in SCENARIOS)
        expected_profit = sum(
            inputs.scenario_weights[sc]
            * ((chosen - cost) * by_scenario[sc] + salvage * (alloc - by_scenario[sc]))
            for sc in SCENARIOS
        )
        rows.append(
            {
                "store_id": store,
                "chosen_price": chosen,
                "price_vs_reference": chosen / inputs.reference_price,
                "unit_cost": cost,
                "margin_pct": (chosen - cost) / chosen,
                "allocated_stock": alloc,
                "capacity": float(inputs.capacity[store]),
                "sales_low": by_scenario["low"],
                "sales_medium": by_scenario["medium"],
                "sales_high": by_scenario["high"],
                "expected_sales": expected_sales,
                "expected_leftover": alloc - expected_sales,
                "expected_revenue": chosen * expected_sales,
                "expected_profit": expected_profit,
                "demand_low": float(demand["low"].loc[store, chosen]),
                "demand_medium": float(demand["medium"].loc[store, chosen]),
                "demand_high": float(demand["high"].loc[store, chosen]),
            }
        )
    recommendations = pd.DataFrame(rows)
    info = {
        "status": status,
        "objective": float(objective.Value()),
        "solver_backend": inputs.solver_backend,
        "solve_time_seconds": round(elapsed, 4),
        "warehouse_stock_used": float(recommendations["allocated_stock"].sum()),
        "warehouse_stock": inputs.warehouse_stock,
        "stores": len(stores),
        "mean_price": float(recommendations["chosen_price"].mean()),
        "expected_service_level": float(
            recommendations["expected_sales"].sum()
            / max(recommendations["expected_sales"].sum() + recommendations["expected_leftover"].sum(), 1e-9)
        ),
    }
    return info, recommendations


def evaluate_fixed_price_proportional(
    inputs: OptimizationInputs,
    demand: dict[str, pd.DataFrame],
    *,
    price: float | None = None,
) -> dict[str, Any]:
    """Baseline: single uniform price with stock split proportional to P50 demand."""
    chosen = float(inputs.reference_price if price is None else price)
    if chosen <= 0:
        return {"status": "INVALID", "objective": -np.inf}
    stores = list(inputs.base_demand.index)
    # Vector of demand at the fixed price in each scenario (chosen price may not be on ladder).
    d = {
        sc: demand_at_price(
            inputs.base_demand[sc].to_numpy(dtype=float),
            chosen,
            inputs.reference_price,
            inputs.elasticity,
        )
        for sc in SCENARIOS
    }
    weights = inputs.base_demand["medium"].to_numpy(dtype=float)
    if weights.sum() <= 0:
        weights = np.ones(len(stores))
    proportional = inputs.warehouse_stock * weights / weights.sum()
    alloc = np.minimum(proportional, inputs.capacity.reindex(stores).to_numpy(dtype=float))
    # Redistribute any capacity-capped remainder once.
    leftover_stock = max(inputs.warehouse_stock - alloc.sum(), 0.0)
    headroom = np.maximum(
        inputs.capacity.reindex(stores).to_numpy(dtype=float) - alloc, 0.0
    )
    if headroom.sum() > 0:
        alloc += leftover_stock * headroom / headroom.sum()
    costs = inputs.unit_cost.reindex(stores).to_numpy(dtype=float)
    salvage = inputs.salvage_value.reindex(stores).to_numpy(dtype=float)
    expected_profit = 0.0
    expected_sales_total = 0.0
    for sc in SCENARIOS:
        sales = np.minimum(d[sc], alloc)
        expected_profit += inputs.scenario_weights[sc] * float(
            ((chosen - costs) * sales + salvage * (alloc - sales)).sum()
        )
        expected_sales_total += inputs.scenario_weights[sc] * float(sales.sum())
    return {
        "status": "OK",
        "objective": expected_profit,
        "price": chosen,
        "stock_used": float(alloc.sum()),
        "expected_sales": expected_sales_total,
    }


def optimize(
    inputs: OptimizationInputs,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any]]:
    """Solve the MILP and compare against the best fixed-price proportional baseline."""
    demand = scenario_demand(inputs)
    info, recommendations = _solve_milp(inputs, demand)
    if recommendations is None:
        raise ValueError(info.get("message", "Optimization failed"))
    baselines = [
        evaluate_fixed_price_proportional(inputs, demand, price=p)
        for p in sorted(set([inputs.reference_price, *inputs.price_ladder]))
    ]
    feasible_baselines = [b for b in baselines if b["status"] == "OK"]
    best_baseline = max(feasible_baselines, key=lambda b: b["objective"])
    reference_baseline = evaluate_fixed_price_proportional(
        inputs, demand, price=inputs.reference_price
    )
    info["reference_price_baseline"] = reference_baseline
    info["expected_profit_lift_vs_reference_price"] = (
        info["objective"] - reference_baseline["objective"]
    )
    info["best_fixed_price_baseline"] = best_baseline
    info["expected_profit_lift_vs_best_fixed_price"] = (
        info["objective"] - best_baseline["objective"]
    )
    info["expected_profit_lift_pct"] = (
        (info["objective"] - best_baseline["objective"]) / abs(best_baseline["objective"]) * 100
        if abs(best_baseline["objective"]) > 1e-9
        else np.nan
    )
    info["synthetic_warning"] = (
        "Warehouse stock, store capacity, salvage value and unit_cost_synthetic are "
        "assumptions, not observed data. Profit and lift are expected/simulated values."
    )
    return info, recommendations, demand


def verify_solution(
    inputs: OptimizationInputs,
    recommendations: pd.DataFrame,
    demand: dict[str, pd.DataFrame],
    *,
    tol: float = 1e-5,
) -> dict[str, bool]:
    """Verify all hard constraints of the MILP on a returned solution."""
    rec = recommendations.set_index("store_id").reindex(inputs.base_demand.index)
    chosen = rec["chosen_price"]
    alloc = rec["allocated_stock"]
    checks: dict[str, bool] = {
        "total_stock": float(alloc.sum()) <= inputs.warehouse_stock + tol,
        "store_capacity": bool((alloc <= inputs.capacity + tol).all()),
        "nonnegative_allocation": bool((alloc >= -tol).all()),
        "price_bounds": bool(
            ((chosen >= inputs.reference_price * (1 - inputs.max_price_change) - tol)
             & (chosen <= inputs.reference_price * (1 + inputs.max_price_change) + tol)).all()
        ),
        "min_margin": bool(
            (
                (chosen - inputs.unit_cost.reindex(chosen.index))
                / chosen.reindex(chosen.index)
                >= inputs.min_margin - tol
            ).all()
        ),
    }
    for scenario in SCENARIOS:
        sales = rec[f"sales_{scenario}"]
        d_chosen = pd.Series(
            [
                demand[scenario].loc[store, price]
                for store, price in chosen.items()
            ],
            index=chosen.index,
        )
        checks[f"sales_le_demand_{scenario}"] = bool((sales <= d_chosen + tol).all())
        checks[f"sales_le_allocation_{scenario}"] = bool((sales <= alloc + tol).all())
    return checks


def sensitivity_analysis(
    inputs: OptimizationInputs,
    *,
    stock_multipliers: tuple[float, ...] = (0.3, 0.7, 1.0, 1.4),
    elasticity_factors: tuple[float, ...] = (0.7, 1.0, 1.3),
    salvage_ratios: tuple[float, ...] = (0.0, 0.4),
) -> pd.DataFrame:
    """Re-solve the MILP under varied synthetic assumptions and report key outputs."""
    rows = []
    base_stock = inputs.warehouse_stock

    def _run(label: str, **overrides):
        trial = OptimizationInputs(**{**inputs.__dict__, **overrides})
        info, rec, _ = optimize(trial)
        return {
            "variant": label,
            "expected_profit": info["objective"],
            "stock_used": info["warehouse_stock_used"],
            "mean_price": info["mean_price"],
            "service_level": info["expected_service_level"],
            "status": info["status"],
        }

    for mult in stock_multipliers:
        rows.append(_run(f"warehouse_stock x{mult:.1f}", warehouse_stock=base_stock * mult))
    for factor in elasticity_factors:
        rows.append(_run(f"elasticity x{factor:.1f}", elasticity=inputs.elasticity * factor))
    for ratio in salvage_ratios:
        rows.append(
            _run(
                f"salvage {ratio:.0%} of cost",
                salvage_value=inputs.unit_cost * ratio,
            )
        )
    return pd.DataFrame(rows)
