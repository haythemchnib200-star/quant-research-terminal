
import numpy as np
import pandas as pd


def stress_test_portfolio(prices, weights, scenarios=None):
    if prices.empty:
        raise ValueError("Price data is empty.")

    weights = np.asarray(weights, dtype=float)

    if len(weights) != len(prices.columns):
        raise ValueError("Weights must match the number of assets.")

    if not np.isfinite(weights).all():
        raise ValueError("Weights must be finite.")

    if (weights < 0).any():
        raise ValueError("Negative weights are not supported.")

    if not np.isclose(weights.sum(), 1.0):
        raise ValueError("Weights must sum to 1.")

    if scenarios is None:
        scenarios = {
            "Moderate Correction": -0.10,
            "Market Crash": -0.20,
            "Severe Crash": -0.35,
            "Extreme Crash": -0.50
        }

    if not scenarios:
        raise ValueError("At least one scenario is required.")

    results = []

    for scenario_name, market_shock in scenarios.items():

        if not np.isfinite(market_shock):
            raise ValueError("Scenario shocks must be finite.")

        if market_shock < -1:
            raise ValueError("Market shock cannot be below -100%.")

        portfolio_loss = market_shock

        results.append({
            "Scenario": scenario_name,
            "Market Shock": market_shock,
            "Portfolio Return": portfolio_loss,
            "Portfolio Loss": -portfolio_loss
        })

    return pd.DataFrame(results)


def historical_stress_test(prices, weights):
    if prices.empty:
        raise ValueError("Price data is empty.")

    weights = np.asarray(weights, dtype=float)

    if len(weights) != len(prices.columns):
        raise ValueError("Weights must match the number of assets.")

    if not np.isfinite(weights).all():
        raise ValueError("Weights must be finite.")

    if (weights < 0).any():
        raise ValueError("Negative weights are not supported.")

    if not np.isclose(weights.sum(), 1.0):
        raise ValueError("Weights must sum to 1.")

    returns = prices.pct_change(fill_method=None).dropna()

    if returns.empty:
        raise ValueError("Not enough historical data.")

    portfolio_returns = returns.dot(weights)

    worst_day = portfolio_returns.idxmin()

    worst_return = portfolio_returns.loc[worst_day]

    worst_5_days = portfolio_returns.nsmallest(
        min(5, len(portfolio_returns))
    )

    return {
        "Worst Day": worst_day,
        "Worst Daily Return": worst_return,
        "Worst Five Trading Days": worst_5_days,
        "Worst Five-Day Cumulative Return": (
            (1 + worst_5_days).prod() - 1
        )
    }
