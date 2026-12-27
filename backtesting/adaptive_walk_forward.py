
import pandas as pd

from backtesting.engine import moving_average_strategy
from backtesting.metrics import calculate_backtest_metrics
from backtesting.optimizer import optimize_parameters


def adaptive_walk_forward(
    prices,
    train_size=504,
    test_size=126,
    short_windows=(10, 15, 20, 25, 30),
    long_windows=(40, 50, 60, 80, 100),
    commission=0.001,
    slippage=0.0005
):
    if train_size <= max(long_windows):
        raise ValueError("Training window must exceed the largest long MA.")

    if test_size <= 0:
        raise ValueError("Testing window must be positive.")

    if len(prices) < train_size + test_size:
        raise ValueError("Not enough data for adaptive walk-forward validation.")

    if prices.isna().any():
        raise ValueError("Price data contains missing values.")

    fold_results = []
    all_test_returns = []

    start = 0
    fold = 1

    while start + train_size + test_size <= len(prices):

        train_end = start + train_size
        test_end = train_end + test_size

        training_data = prices.iloc[start:train_end]
        testing_data = prices.iloc[train_end:test_end]

        optimization = optimize_parameters(
            training_data,
            short_windows=short_windows,
            long_windows=long_windows,
            commission=commission,
            slippage=slippage
        )

        best_short = optimization["Best Short MA"]
        best_long = optimization["Best Long MA"]

        # Include training history to warm up moving averages.
        test_history = prices.iloc[
            train_end - best_long:test_end
        ]

        backtest = moving_average_strategy(
            test_history,
            short_window=best_short,
            long_window=best_long,
            commission=commission,
            slippage=slippage
        )

        test_backtest = backtest.loc[testing_data.index]

        metrics = calculate_backtest_metrics(test_backtest)

        fold_results.append({
            "Fold": fold,
            "Best Short MA": best_short,
            "Best Long MA": best_long,
            "Training Sharpe": optimization["Best Sharpe Ratio"],
            "Testing Return": metrics["Total Return"],
            "Testing Sharpe": metrics["Sharpe Ratio"],
            "Testing Drawdown": metrics["Maximum Drawdown"],
            "Number of Trades": metrics["Number of Trades"]
        })

        all_test_returns.append(
            test_backtest["Strategy Return"]
        )

        start += test_size
        fold += 1

    combined_returns = pd.concat(all_test_returns)

    combined_equity = (
        1 + combined_returns.fillna(0)
    ).cumprod()

    return {
        "Fold Results": pd.DataFrame(fold_results),
        "Combined Returns": combined_returns,
        "Combined Equity": combined_equity,
        "Number of Folds": len(fold_results)
    }
