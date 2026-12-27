
import pandas as pd


def moving_average_strategy(
    prices,
    short_window=20,
    long_window=50,
    commission=0.001,
    slippage=0.0005
):
    if short_window <= 0 or long_window <= 0:
        raise ValueError("Moving average windows must be positive.")

    if short_window >= long_window:
        raise ValueError("Short window must be smaller than long window.")

    if len(prices) <= long_window:
        raise ValueError("Not enough price data.")

    if commission < 0 or slippage < 0:
        raise ValueError("Trading costs cannot be negative.")

    data = pd.DataFrame({"Price": prices.copy()})

    data["Short MA"] = data["Price"].rolling(short_window).mean()
    data["Long MA"] = data["Price"].rolling(long_window).mean()

    data["Signal"] = (
        data["Short MA"] > data["Long MA"]
    ).astype(int)

    # Execute the signal on the next period.
    data["Position"] = data["Signal"].shift(1).fillna(0)

    data["Market Return"] = data["Price"].pct_change(fill_method=None)

    data["Position Change"] = (
        data["Position"].diff().abs().fillna(data["Position"].abs())
    )

    data["Trading Cost"] = (
        data["Position Change"] * (commission + slippage)
    )

    data["Gross Strategy Return"] = (
        data["Position"] * data["Market Return"]
    )

    data["Strategy Return"] = (
        data["Gross Strategy Return"] - data["Trading Cost"]
    )

    data["Buy & Hold Return"] = data["Market Return"]

    data["Strategy Equity"] = (
        1 + data["Strategy Return"].fillna(0)
    ).cumprod()

    data["Buy & Hold Equity"] = (
        1 + data["Buy & Hold Return"].fillna(0)
    ).cumprod()

    return data
