
import numpy as np
import pandas as pd
import pytest

from data.data_validation import (
    validate_market_data,
    clean_market_data
)

from research.indicators import calculate_correlation

from backtesting.engine import moving_average_strategy

from backtesting.execution import (
    simulate_execution,
    execution_summary
)

from backtesting.metrics import calculate_backtest_metrics


@pytest.fixture
def market_data():
    np.random.seed(42)

    dates = pd.date_range(
        "2022-01-01",
        periods=400,
        freq="B"
    )

    returns = np.random.normal(
        0.0005,
        0.015,
        400
    )

    close = 100 * np.cumprod(1 + returns)

    data = pd.DataFrame({
        "Open": close * 0.999,
        "High": close * 1.01,
        "Low": close * 0.99,
        "Close": close,
        "Volume": np.random.randint(
            100000,
            1000000,
            400
        )
    }, index=dates)

    return data


def test_market_data_pipeline(market_data):
    cleaned = clean_market_data(market_data)

    assert validate_market_data(cleaned)
    assert len(cleaned) == 400


def test_correlation_pipeline(market_data):
    cleaned = clean_market_data(market_data)

    returns = cleaned["Close"].pct_change().dropna()

    benchmark_returns = (
        returns * 0.8
        + np.random.default_rng(42).normal(
            0, 0.005, len(returns)
        )
    )

    correlation = calculate_correlation(
        returns,
        benchmark_returns
    )

    assert np.isfinite(correlation)
    assert -1 <= correlation <= 1


def test_backtesting_pipeline(market_data):
    cleaned = clean_market_data(market_data)

    backtest = moving_average_strategy(
        cleaned["Close"],
        short_window=20,
        long_window=50
    )

    assert not backtest.empty
    assert "Strategy Return" in backtest.columns
    assert "Strategy Equity" in backtest.columns


def test_execution_pipeline(market_data):
    cleaned = clean_market_data(market_data)

    backtest = moving_average_strategy(
        cleaned["Close"],
        short_window=20,
        long_window=50
    )

    execution = simulate_execution(
        cleaned["Close"],
        backtest["Signal"],
        initial_capital=10000
    )

    summary = execution_summary(execution)

    assert not execution.empty
    assert summary["Final Equity"] > 0
    assert summary["Total Trading Costs"] >= 0


def test_metrics_pipeline(market_data):
    cleaned = clean_market_data(market_data)

    backtest = moving_average_strategy(
        cleaned["Close"],
        short_window=20,
        long_window=50
    )

    metrics = calculate_backtest_metrics(backtest)

    assert "Total Return" in metrics
    assert "Sharpe Ratio" in metrics
    assert "Maximum Drawdown" in metrics
