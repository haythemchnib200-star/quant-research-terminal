
import numpy as np
import pandas as pd
import statsmodels.api as sm

from statsmodels.tsa.stattools import coint


def analyze_pair(
    prices_a,
    prices_b,
    entry_threshold=2.0,
    exit_threshold=0.5
):
    if not isinstance(prices_a, pd.Series):
        raise TypeError("First asset prices must be a Series.")

    if not isinstance(prices_b, pd.Series):
        raise TypeError("Second asset prices must be a Series.")

    if entry_threshold <= 0:
        raise ValueError("Entry threshold must be positive.")

    if exit_threshold < 0 or exit_threshold >= entry_threshold:
        raise ValueError("Exit threshold must be non-negative and below entry.")

    combined = pd.concat(
        [
            prices_a.rename("Asset A"),
            prices_b.rename("Asset B")
        ],
        axis=1
    ).dropna()

    if len(combined) < 60:
        raise ValueError("At least 60 overlapping observations are required.")

    if not np.isfinite(combined.to_numpy()).all():
        raise ValueError("Prices contain infinite values.")

    if (combined <= 0).any().any():
        raise ValueError("Prices must be positive.")

    correlation = combined["Asset A"].corr(combined["Asset B"])

    X = sm.add_constant(combined["Asset B"])

    regression = sm.OLS(
        combined["Asset A"],
        X
    ).fit()

    hedge_ratio = regression.params["Asset B"]

    spread = (
        combined["Asset A"]
        - hedge_ratio * combined["Asset B"]
    )

    spread_mean = spread.mean()
    spread_std = spread.std()

    if spread_std == 0 or not np.isfinite(spread_std):
        raise ValueError("Spread has zero or invalid volatility.")

    z_score = (spread - spread_mean) / spread_std

    coint_stat, p_value, critical_values = coint(
        combined["Asset A"],
        combined["Asset B"]
    )

    signals = pd.Series(
        0,
        index=combined.index,
        dtype=int
    )

    signals[z_score < -entry_threshold] = 1
    signals[z_score > entry_threshold] = -1

    signals[z_score.abs() < exit_threshold] = 0

    return {
        "Prices": combined,
        "Correlation": correlation,
        "Hedge Ratio": hedge_ratio,
        "Spread": spread,
        "Z-Score": z_score,
        "Cointegration Statistic": coint_stat,
        "Cointegration P-Value": p_value,
        "Critical Values": critical_values,
        "Signals": signals
    }


def backtest_pairs_strategy(
    pair_results,
    initial_capital=10000
):
    prices = pair_results["Prices"]
    hedge_ratio = pair_results["Hedge Ratio"]
    signals = pair_results["Signals"]

    if initial_capital <= 0:
        raise ValueError("Initial capital must be positive.")

    returns_a = prices["Asset A"].pct_change(fill_method=None)
    returns_b = prices["Asset B"].pct_change(fill_method=None)

    # Shift signals to avoid using today's closing price
    # to trade during today's return.
    position = signals.shift(1).fillna(0)

    # Long spread: long A and short B.
    # Short spread: short A and long B.
    gross_returns = (
        position * (
            returns_a - hedge_ratio * returns_b
        )
    ) / (1 + abs(hedge_ratio))

    strategy_returns = gross_returns.fillna(0)

    equity = initial_capital * (
        1 + strategy_returns
    ).cumprod()

    results = pd.DataFrame({
        "Spread": pair_results["Spread"],
        "Z-Score": pair_results["Z-Score"],
        "Signal": signals,
        "Position": position,
        "Strategy Return": strategy_returns,
        "Equity": equity
    })

    return results
