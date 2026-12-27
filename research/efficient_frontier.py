
import numpy as np
import pandas as pd


def generate_efficient_frontier(
    prices,
    simulations=5000,
    risk_free_rate=0.02
):
    returns = prices.pct_change(fill_method=None).dropna()

    mean_returns = returns.mean().values * 252
    covariance = returns.cov().values * 252

    number_of_assets = len(mean_returns)

    results = []

    rng = np.random.default_rng(42)

    for _ in range(simulations):
        weights = rng.random(number_of_assets)
        weights /= weights.sum()

        portfolio_return = np.dot(weights, mean_returns)

        portfolio_volatility = np.sqrt(
            weights.T @ covariance @ weights
        )

        sharpe = (
            (portfolio_return - risk_free_rate) / portfolio_volatility
            if portfolio_volatility > 0 else np.nan
        )

        results.append({
            "Return": portfolio_return,
            "Volatility": portfolio_volatility,
            "Sharpe": sharpe
        })

    return pd.DataFrame(results)
