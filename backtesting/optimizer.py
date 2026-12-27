
import pandas as pd

from backtesting.engine import moving_average_strategy
from backtesting.metrics import calculate_backtest_metrics


def optimize_parameters(
    prices,
    short_windows=(10, 15, 20, 25, 30),
    long_windows=(40, 50, 60, 80, 100),
    commission=0.001,
    slippage=0.0005
):
    results = []

    for short_window in short_windows:
        for long_window in long_windows:

            if short_window >= long_window:
                continue

            if len(prices) <= long_window:
                continue

            backtest = moving_average_strategy(
                prices,
                short_window=short_window,
                long_window=long_window,
                commission=commission,
                slippage=slippage
            )

            metrics = calculate_backtest_metrics(backtest)

            results.append({
                "Short MA": short_window,
                "Long MA": long_window,
                "Sharpe Ratio": metrics["Sharpe Ratio"],
                "Total Return": metrics["Total Return"],
                "Maximum Drawdown": metrics["Maximum Drawdown"]
            })

    if not results:
        raise ValueError("No valid parameter combinations.")

    results_df = pd.DataFrame(results)

    results_df = results_df.dropna(
        subset=["Sharpe Ratio"]
    )

    if results_df.empty:
        raise ValueError("No valid Sharpe ratios available.")

    best_parameters = results_df.sort_values(
        "Sharpe Ratio",
        ascending=False
    ).iloc[0]

    return {
        "Best Short MA": int(best_parameters["Short MA"]),
        "Best Long MA": int(best_parameters["Long MA"]),
        "Best Sharpe Ratio": best_parameters["Sharpe Ratio"],
        "All Results": results_df
    }
