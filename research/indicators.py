
import numpy as np
import pandas as pd


def calculate_returns(prices):
    simple_returns = prices.pct_change(fill_method=None)
    log_returns = np.log(prices / prices.shift(1))

    return pd.DataFrame({
        "Simple Return": simple_returns,
        "Log Return": log_returns
    })


def calculate_statistics(returns, periods_per_year=252):
    returns = returns.dropna()

    mean_return = returns.mean()
    volatility = returns.std()

    annualized_return = mean_return * periods_per_year
    annualized_volatility = volatility * np.sqrt(periods_per_year)

    return {
        "Mean Return": mean_return,
        "Volatility": volatility,
        "Annualized Return": annualized_return,
        "Annualized Volatility": annualized_volatility
    }


def calculate_correlation(returns_1, returns_2):
    combined = pd.concat(
        [returns_1, returns_2],
        axis=1
    ).dropna()

    if len(combined) < 2:
        raise ValueError("Not enough overlapping data to calculate correlation.")

    return combined.iloc[:, 0].corr(combined.iloc[:, 1])
