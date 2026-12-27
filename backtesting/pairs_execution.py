
import numpy as np
import pandas as pd


def backtest_pairs_execution(
    prices_a,
    prices_b,
    rolling_results,
    initial_capital=10000,
    commission=0.001,
    slippage=0.0005
):
    if not isinstance(prices_a, pd.Series):
        raise TypeError("Asset A prices must be a Series.")

    if not isinstance(prices_b, pd.Series):
        raise TypeError("Asset B prices must be a Series.")

    if initial_capital <= 0:
        raise ValueError("Initial capital must be positive.")

    if commission < 0 or slippage < 0:
        raise ValueError("Trading costs cannot be negative.")

    required_columns = ["Signal", "Hedge Ratio"]

    for column in required_columns:
        if column not in rolling_results.columns:
            raise ValueError(f"Missing column: {column}")

    prices = pd.concat(
        [
            prices_a.rename("Asset A"),
            prices_b.rename("Asset B")
        ],
        axis=1
    ).dropna()

    if not np.isfinite(prices.to_numpy()).all():
        raise ValueError("Prices contain infinite values.")

    if (prices <= 0).any().any():
        raise ValueError("Prices must be positive.")

    data = rolling_results[required_columns].join(
        prices,
        how="inner"
    ).dropna()

    if data.empty:
        raise ValueError("No overlapping observations.")

    if not data["Signal"].isin([-1, 0, 1]).all():
        raise ValueError("Signals must be -1, 0, or 1.")

    if not np.isfinite(data["Hedge Ratio"]).all():
        raise ValueError("Hedge ratios must be finite.")

    # Calculate target portfolio weights.
    hedge_ratio = data["Hedge Ratio"]
    signal = data["Signal"]

    denominator = 1 + hedge_ratio.abs()

    target_weight_a = signal / denominator
    target_weight_b = (
        -signal * hedge_ratio / denominator
    )

    # Execute yesterday's target weights today.
    weight_a = target_weight_a.shift(1).fillna(0)
    weight_b = target_weight_b.shift(1).fillna(0)

    # Calculate daily asset returns.
    returns_a = data["Asset A"].pct_change(
        fill_method=None
    )

    returns_b = data["Asset B"].pct_change(
        fill_method=None
    )

    # Calculate actual portfolio returns.
    gross_returns = (
        weight_a * returns_a
        + weight_b * returns_b
    )

    # Calculate portfolio turnover.
    turnover_a = weight_a.diff().abs().fillna(
        weight_a.abs()
    )

    turnover_b = weight_b.diff().abs().fillna(
        weight_b.abs()
    )

    turnover = turnover_a + turnover_b

    # Costs are charged on traded portfolio notional.
    trading_cost = turnover * (
        commission + slippage
    )

    strategy_returns = (
        gross_returns - trading_cost
    ).fillna(0)

    equity = initial_capital * (
        1 + strategy_returns
    ).cumprod()

    results = pd.DataFrame({
        "Signal": signal,
        "Hedge Ratio": hedge_ratio,
        "Asset A Weight": weight_a,
        "Asset B Weight": weight_b,
        "Asset A Return": returns_a,
        "Asset B Return": returns_b,
        "Gross Return": gross_returns,
        "Turnover": turnover,
        "Trading Cost": trading_cost,
        "Strategy Return": strategy_returns,
        "Equity": equity
    })

    return results
