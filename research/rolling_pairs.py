
import numpy as np
import pandas as pd
import statsmodels.api as sm


def generate_pairs_signals(
    z_scores,
    entry_threshold=2.0,
    exit_threshold=0.5
):
    if entry_threshold <= 0:
        raise ValueError("Entry threshold must be positive.")

    if exit_threshold < 0 or exit_threshold >= entry_threshold:
        raise ValueError("Exit threshold must be below entry threshold.")

    if not isinstance(z_scores, pd.Series):
        raise TypeError("Z-scores must be a pandas Series.")

    signals = pd.Series(
        0,
        index=z_scores.index,
        dtype=int
    )

    position = 0

    for date, z_score in z_scores.items():

        if not np.isfinite(z_score):
            signals.loc[date] = position
            continue

        if position == 0:

            if z_score <= -entry_threshold:
                position = 1

            elif z_score >= entry_threshold:
                position = -1

        elif position == 1:

            if z_score >= -exit_threshold:
                position = 0

        elif position == -1:

            if z_score <= exit_threshold:
                position = 0

        signals.loc[date] = position

    return signals


def rolling_pairs_analysis(
    prices_a,
    prices_b,
    window=126,
    entry_threshold=2.0,
    exit_threshold=0.5
):
    if not isinstance(prices_a, pd.Series):
        raise TypeError("First asset prices must be a Series.")

    if not isinstance(prices_b, pd.Series):
        raise TypeError("Second asset prices must be a Series.")

    if window < 60:
        raise ValueError("Window must be at least 60 observations.")

    prices = pd.concat(
        [
            prices_a.rename("Asset A"),
            prices_b.rename("Asset B")
        ],
        axis=1
    ).dropna()

    if len(prices) <= window:
        raise ValueError("Not enough data for rolling analysis.")

    if not np.isfinite(prices.to_numpy()).all():
        raise ValueError("Prices contain infinite values.")

    if (prices <= 0).any().any():
        raise ValueError("Prices must be positive.")

    results = []

    for i in range(window, len(prices)):

        historical = prices.iloc[i - window:i]

        regression = sm.OLS(
            historical["Asset A"],
            sm.add_constant(historical["Asset B"])
        ).fit()

        hedge_ratio = regression.params["Asset B"]

        historical_spread = (
            historical["Asset A"]
            - hedge_ratio * historical["Asset B"]
        )

        spread_mean = historical_spread.mean()
        spread_std = historical_spread.std()

        current_spread = (
            prices["Asset A"].iloc[i]
            - hedge_ratio * prices["Asset B"].iloc[i]
        )

        z_score = (
            (current_spread - spread_mean) / spread_std
            if spread_std > 0 else np.nan
        )

        results.append({
            "Date": prices.index[i],
            "Hedge Ratio": hedge_ratio,
            "Spread": current_spread,
            "Z-Score": z_score
        })

    result = pd.DataFrame(results).set_index("Date")

    result["Signal"] = generate_pairs_signals(
        result["Z-Score"],
        entry_threshold,
        exit_threshold
    )

    return result


def backtest_rolling_pairs(
    prices_a,
    prices_b,
    rolling_results,
    initial_capital=10000,
    commission=0.001,
    slippage=0.0005
):
    if initial_capital <= 0:
        raise ValueError("Initial capital must be positive.")

    if commission < 0 or slippage < 0:
        raise ValueError("Trading costs cannot be negative.")

    prices = pd.concat(
        [
            prices_a.rename("Asset A"),
            prices_b.rename("Asset B")
        ],
        axis=1
    ).dropna()

    aligned = rolling_results.join(
        prices,
        how="inner"
    )

    if aligned.empty:
        raise ValueError("No overlapping observations.")

    returns_a = aligned["Asset A"].pct_change(fill_method=None)
    returns_b = aligned["Asset B"].pct_change(fill_method=None)

    position = aligned["Signal"].shift(1).fillna(0)
    hedge_ratio = aligned["Hedge Ratio"].shift(1)

    gross_returns = (
        position * (
            returns_a - hedge_ratio * returns_b
        )
    ) / (1 + hedge_ratio.abs())

    position_change = position.diff().abs().fillna(
        position.abs()
    )

    trading_cost = position_change * (
        commission + slippage
    )

    strategy_returns = (
        gross_returns - trading_cost
    ).fillna(0)

    equity = initial_capital * (
        1 + strategy_returns
    ).cumprod()

    return pd.DataFrame({
        "Spread": aligned["Spread"],
        "Z-Score": aligned["Z-Score"],
        "Signal": aligned["Signal"],
        "Position": position,
        "Strategy Return": strategy_returns,
        "Trading Cost": trading_cost,
        "Equity": equity
    })
