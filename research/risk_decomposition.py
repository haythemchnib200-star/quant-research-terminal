
import numpy as np
import pandas as pd


def calculate_risk_decomposition(
    prices,
    weights,
    periods_per_year=252
):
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

    if periods_per_year <= 0:
        raise ValueError("Periods per year must be positive.")

    returns = prices.pct_change(fill_method=None).dropna()

    if len(returns) < 2:
        raise ValueError("Not enough return observations.")

    covariance = returns.cov().values * periods_per_year

    portfolio_variance = weights @ covariance @ weights

    if portfolio_variance <= 0:
        raise ValueError("Portfolio variance must be positive.")

    portfolio_volatility = np.sqrt(portfolio_variance)

    marginal_contributions = (
        covariance @ weights
    ) / portfolio_volatility

    component_contributions = (
        weights * marginal_contributions
    )

    percentage_contributions = (
        component_contributions / portfolio_volatility
    )

    individual_volatility = (
        returns.std().values * np.sqrt(periods_per_year)
    )

    results = pd.DataFrame({
        "Weight": weights,
        "Individual Volatility": individual_volatility,
        "Marginal Contribution": marginal_contributions,
        "Component Contribution": component_contributions,
        "Risk Contribution (%)": percentage_contributions * 100
    }, index=prices.columns)

    return {
        "Risk Decomposition": results,
        "Portfolio Volatility": portfolio_volatility,
        "Portfolio Variance": portfolio_variance
    }
