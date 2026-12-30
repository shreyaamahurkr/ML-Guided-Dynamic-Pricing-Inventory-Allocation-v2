"""Phase 3 MILP constraint, baseline and sensitivity tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pricing_opt.optimizer import (
    evaluate_fixed_price_proportional,
    optimize,
    prepare_inputs,
    scenario_demand,
    sensitivity_analysis,
    verify_solution,
)


def _forecast(n_stores: int = 5, heterogeneous_costs: bool = False) -> pd.DataFrame:
    rows = []
    for s in range(n_stores):
        level = 10.0 + 3.0 * s
        cost = 0.45 + 0.08 * s if heterogeneous_costs else 0.65
        for day in range(7):
            rows.append(
                {
                    "dt": pd.Timestamp("2024-07-01") + pd.Timedelta(days=day),
                    "store_id": f"S{s}",
                    "product_id": "P1",
                    "effective_price": 1.0,
                    "unit_cost_synthetic": cost,
                    "p10": level * 0.6,
                    "p50": level,
                    "p90": level * 1.4,
                }
            )
    return pd.DataFrame(rows)


def test_prepare_inputs_and_homogeneous_solution():
    forecast = _forecast()
    inputs = prepare_inputs(forecast, elasticity=-1.0)
    assert inputs.base_demand.shape == (5, 3)
    assert inputs.warehouse_stock > 0
    assert set(inputs.scenario_weights) == {"low", "medium", "high"}
    assert sum(inputs.scenario_weights.values()) == pytest.approx(1.0)
    info, rec, demand = optimize(inputs)
    assert info["status"] in ("OPTIMAL", "FEASIBLE")
    assert all(verify_solution(inputs, rec, demand).values())
    assert info["objective"] >= info["best_fixed_price_baseline"]["objective"] - 1e-6
    assert info["objective"] >= info["reference_price_baseline"]["objective"] - 1e-6


def test_heterogeneous_costs_yield_price_differentiation():
    forecast = _forecast(heterogeneous_costs=True)
    inputs = prepare_inputs(
        forecast, elasticity=-1.5, max_price_change=0.25, warehouse_multiplier=0.3
    )
    info, rec, demand = optimize(inputs)
    assert all(verify_solution(inputs, rec, demand).values())
    assert rec["chosen_price"].nunique() > 1, "Expected store-specific prices with varied costs"
    assert info["expected_profit_lift_vs_best_fixed_price"] > 0
    assert info["objective"] >= info["best_fixed_price_baseline"]["objective"] - 1e-6


def test_demand_decreases_with_price():
    inputs = prepare_inputs(_forecast(), elasticity=-1.2)
    demand = scenario_demand(inputs)
    for scenario in ("low", "medium", "high"):
        assert np.all(np.diff(demand[scenario].to_numpy(), axis=1) <= 1e-9)


def test_infeasible_parameters_give_clear_errors():
    forecast = _forecast()
    with pytest.raises(ValueError, match="min_margin"):
        prepare_inputs(forecast, min_margin=0.99)
    with pytest.raises(ValueError, match="No candidate price"):
        prepare_inputs(forecast, max_price_change=0.001, price_ladder=[1.5, 2.0])
    with pytest.raises(ValueError, match="scenario_weights"):
        prepare_inputs(forecast, scenario_weights={"low": 1.0})
    with pytest.raises(ValueError, match="positive"):
        prepare_inputs(forecast, warehouse_stock=-1.0)


def test_baseline_respects_capacity_and_stock():
    inputs = prepare_inputs(
        _forecast(n_stores=3), elasticity=-1.0, warehouse_multiplier=0.5
    )
    result = evaluate_fixed_price_proportional(inputs, scenario_demand(inputs))
    assert result["status"] == "OK"
    assert result["stock_used"] <= inputs.warehouse_stock + 1e-6


def test_sensitivity_analysis_runs_and_changes_profit():
    inputs = prepare_inputs(_forecast(), elasticity=-1.0)
    table = sensitivity_analysis(inputs)
    assert len(table) == 9
    assert set(table["status"]) == {"OPTIMAL"}
    assert table["expected_profit"].nunique() > 1
    assert "elasticity" not in table.columns or "variant" in table.columns
