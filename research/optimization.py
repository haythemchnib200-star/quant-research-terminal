
import numpy as np
from scipy.optimize import minimize


def optimize_portfolio(prices, risk_free_rate=0.02):
    returns = prices.pct_change(fill_method=None).dropna()

    mean_returns = returns.mean().values * 252
    covariance = returns.cov().values * 252

    number_of_assets = len(mean_returns)

    def portfolio_return(weights):
        return np.dot(weights, mean_returns)

    def portfolio_volatility(weights):
        return np.sqrt(
            weights.T @ covariance @ weights
        )

    def negative_sharpe(weights):
        volatility = portfolio_volatility(weights)

        if volatility == 0:
            return 1e10

        return -(
            portfolio_return(weights) - risk_free_rate
        ) / volatility

    constraints = [
        {"type": "eq", "fun": lambda weights: np.sum(weights) - 1}
    ]

    bounds = tuple(
        (0, 1) for _ in range(number_of_assets)
    )

    initial_weights = np.ones(number_of_assets) / number_of_assets

    min_volatility = minimize(
        portfolio_volatility,
        initial_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints
    )

    max_sharpe = minimize(
        negative_sharpe,
        initial_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints
    )

    if not min_volatility.success or not max_sharpe.success:
        raise ValueError("Portfolio optimization failed.")

    return {
        "Minimum Volatility Weights": min_volatility.x,
        "Maximum Sharpe Weights": max_sharpe.x,
        "Minimum Volatility": portfolio_volatility(min_volatility.x),
        "Maximum Sharpe Ratio": -negative_sharpe(max_sharpe.x),
        "Maximum Sharpe Return": portfolio_return(max_sharpe.x)
    }
