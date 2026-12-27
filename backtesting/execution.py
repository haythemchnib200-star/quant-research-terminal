
import numpy as np
import pandas as pd


def simulate_execution(
    prices,
    signals,
    initial_capital=10000,
    position_size=1.0,
    commission=0.001,
    slippage=0.0005
):
    if not isinstance(prices, pd.Series):
        raise TypeError("Prices must be a pandas Series.")

    if not isinstance(signals, pd.Series):
        raise TypeError("Signals must be a pandas Series.")

    if initial_capital <= 0:
        raise ValueError("Initial capital must be positive.")

    if not 0 < position_size <= 1:
        raise ValueError("Position size must be between 0 and 1.")

    if commission < 0 or slippage < 0:
        raise ValueError("Trading costs cannot be negative.")

    data = pd.concat(
        [
            prices.rename("Price"),
            signals.rename("Signal")
        ],
        axis=1
    ).dropna()

    if len(data) < 2:
        raise ValueError("At least two observations are required.")

    if not np.isfinite(data.to_numpy(dtype=float)).all():
        raise ValueError("Input data contains invalid values.")

    if (data["Price"] <= 0).any():
        raise ValueError("Prices must be positive.")

    if not data["Signal"].isin([-1, 0, 1]).all():
        raise ValueError("Signals must be -1, 0, or 1.")

    data["Position"] = (
        data["Signal"].shift(1).fillna(0)
        * position_size
    )

    data["Market Return"] = data["Price"].pct_change(
        fill_method=None
    ).fillna(0)

    data["Position Change"] = (
        data["Position"].diff().abs()
    ).fillna(data["Position"].abs())

    data["Turnover"] = data["Position Change"]

    data["Commission"] = (
        data["Turnover"] * commission
    )

    data["Slippage"] = (
        data["Turnover"] * slippage
    )

    data["Total Trading Cost"] = (
        data["Commission"] + data["Slippage"]
    )

    data["Gross Return"] = (
        data["Position"] * data["Market Return"]
    )

    data["Net Return"] = (
        data["Gross Return"]
        - data["Total Trading Cost"]
    )

    data["Equity"] = initial_capital * (
        1 + data["Net Return"]
    ).cumprod()

    data["Capital Used"] = (
        data["Equity"].shift(1).fillna(initial_capital)
        * data["Position"].abs()
    )

    return data


def execution_summary(execution_data):
    if execution_data.empty:
        raise ValueError("Execution data is empty.")

    equity = execution_data["Equity"]

    return {
        "Initial Capital": float(equity.iloc[0] / (
            1 + execution_data["Net Return"].iloc[0]
        )),
        "Final Equity": float(equity.iloc[-1]),
        "Total Return": float(
            equity.iloc[-1] / (
                equity.iloc[0] /
                (1 + execution_data["Net Return"].iloc[0])
            ) - 1
        ),
        "Total Commission": float(
            execution_data["Commission"].sum()
        ),
        "Total Slippage": float(
            execution_data["Slippage"].sum()
        ),
        "Total Trading Costs": float(
            execution_data["Total Trading Cost"].sum()
        ),
        "Total Turnover": float(
            execution_data["Turnover"].sum()
        ),
        "Number of Position Changes": int(
            (execution_data["Position Change"] > 0).sum()
        )
    }
