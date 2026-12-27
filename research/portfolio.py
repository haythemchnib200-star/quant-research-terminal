
import numpy as np
import pandas as pd


def calculate_portfolio_metrics(prices, weights, risk_free_rate=0.02):
    returns = prices.pct_change(fill_method=None).dropna()

    weights = np.array(weights, dtype=float)

    if len(weights) != len(returns.columns):
        raise ValueError("Number of weights must match number of assets.")

    if not np.isclose(weights.sum(), 1.0):
        raise ValueError("Portfolio weights must sum to 1.")

    if (weights < 0).any():
        raise ValueError("Negative weights are not supported yet.")

    portfolio_returns = returns.dot(weights)

    annual_return = portfolio_returns.mean() * 252
    annual_volatility = portfolio_returns.std() * np.sqrt(252)

    sharpe_ratio = (
        (annual_return - risk_free_rate) / annual_volatility
        if annual_volatility > 0 else np.nan
    )

    cumulative_returns = (1 + portfolio_returns).cumprod()

    return {
        "Portfolio Returns": portfolio_returns,
        "Cumulative Returns": cumulative_returns,
        "Annualized Return": annual_return,
        "Annualized Volatility": annual_volatility,
        "Sharpe Ratio": sharpe_ratio
    }
