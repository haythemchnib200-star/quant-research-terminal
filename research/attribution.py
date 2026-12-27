
import numpy as np
import pandas as pd


def calculate_performance_attribution(prices, weights):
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
        raise ValueError("Not enough price data.")

    # Daily contribution of each asset.
    contributions = returns.mul(weights, axis=1)

    # Total portfolio return for each period.
    portfolio_returns = contributions.sum(axis=1)

    total_return = (1 + portfolio_returns).prod() - 1

    # Geometrically link each asset's daily contribution
    # to produce an additive attribution over the full period.
    cumulative_contributions = contributions.mul(
        (1 + portfolio_returns.shift(1).fillna(0)).cumprod(),
        axis=0
    ).sum()

    attribution = pd.DataFrame({
        "Weight": weights,
        "Asset Return": (1 + returns).prod() - 1,
        "Contribution": cumulative_contributions
    }, index=prices.columns)

    attribution["Contribution (%)"] = (
        attribution["Contribution"] / total_return * 100
        if not np.isclose(total_return, 0)
        else np.nan
    )

    return {
        "Attribution": attribution,
        "Portfolio Returns": portfolio_returns,
        "Portfolio Total Return": total_return
    }
