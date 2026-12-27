
import pandas as pd

from backtesting.engine import moving_average_strategy
from backtesting.metrics import calculate_backtest_metrics


def rolling_walk_forward(
    prices,
    short_window=20,
    long_window=50,
    train_size=504,
    test_size=126,
    commission=0.001,
    slippage=0.0005
):
    if short_window <= 0 or long_window <= 0:
        raise ValueError("Moving average windows must be positive.")

    if short_window >= long_window:
        raise ValueError("Short window must be smaller than long window.")

    if train_size <= long_window:
        raise ValueError("Training window must be larger than long window.")

    if test_size <= 0:
        raise ValueError("Testing window must be positive.")

    if len(prices) < train_size + test_size:
        raise ValueError("Not enough data for walk-forward validation.")

    results = []
    test_equity_curves = []

    start = 0
    fold = 1

    while start + train_size + test_size <= len(prices):

        train_end = start + train_size
        test_end = train_end + test_size

        training_data = prices.iloc[start:train_end]
        testing_data = prices.iloc[train_end:test_end]

        # Include training history to calculate indicators correctly.
        test_history = prices.iloc[
            train_end - long_window:test_end
        ]

        test_backtest = moving_average_strategy(
            test_history,
            short_window=short_window,
            long_window=long_window,
            commission=commission,
            slippage=slippage
        )

        # Keep only returns belonging to the test period.
        test_backtest = test_backtest.loc[testing_data.index]

        metrics = calculate_backtest_metrics(test_backtest)

        results.append({
            "Fold": fold,
            "Training Start": training_data.index[0],
            "Training End": training_data.index[-1],
            "Testing Start": testing_data.index[0],
            "Testing End": testing_data.index[-1],
            "Total Return": metrics["Total Return"],
            "Sharpe Ratio": metrics["Sharpe Ratio"],
            "Maximum Drawdown": metrics["Maximum Drawdown"],
            "Number of Trades": metrics["Number of Trades"]
        })

        test_equity_curves.append(
            test_backtest["Strategy Equity"].rename(f"Fold {fold}")
        )

        start += test_size
        fold += 1

    results_df = pd.DataFrame(results)

    combined_returns = pd.concat(
        [
            moving_average_strategy(
                prices.iloc[
                    train_end - long_window:
                    train_end + test_size
                ],
                short_window=short_window,
                long_window=long_window,
                commission=commission,
                slippage=slippage
            )["Strategy Return"].loc[testing_data.index]
            for train_end in range(
                train_size,
                len(prices) - test_size + 1,
                test_size
            )
            for testing_data in [prices.iloc[train_end:train_end + test_size]]
        ]
    )

    combined_equity = (1 + combined_returns.fillna(0)).cumprod()

    return {
        "Fold Results": results_df,
        "Combined Returns": combined_returns,
        "Combined Equity": combined_equity,
        "Number of Folds": len(results_df)
    }
