
import pandas as pd

from backtesting.engine import moving_average_strategy
from backtesting.metrics import calculate_backtest_metrics


def walk_forward_split(prices, train_ratio=0.70):
    if not 0 < train_ratio < 1:
        raise ValueError("Train ratio must be between 0 and 1.")

    if len(prices) < 10:
        raise ValueError("Not enough observations for validation.")

    split_index = int(len(prices) * train_ratio)

    training_data = prices.iloc[:split_index]
    testing_data = prices.iloc[split_index:]

    return training_data, testing_data


def validate_strategy(
    prices,
    short_window=20,
    long_window=50,
    train_ratio=0.70,
    commission=0.001,
    slippage=0.0005
):
    training_data, testing_data = walk_forward_split(
        prices,
        train_ratio
    )

    training_backtest = moving_average_strategy(
        training_data,
        short_window,
        long_window,
        commission,
        slippage
    )

    testing_backtest = moving_average_strategy(
        testing_data,
        short_window,
        long_window,
        commission,
        slippage
    )

    return {
        "Training Metrics": calculate_backtest_metrics(training_backtest),
        "Testing Metrics": calculate_backtest_metrics(testing_backtest),
        "Training Backtest": training_backtest,
        "Testing Backtest": testing_backtest
    }
