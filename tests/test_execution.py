
import numpy as np
import pandas as pd
import pytest

from backtesting.execution import (
    simulate_execution,
    execution_summary
)


@pytest.fixture
def sample_data():
    dates = pd.date_range(
        "2024-01-01",
        periods=100,
        freq="B"
    )

    prices = pd.Series(
        np.linspace(100, 120, 100),
        index=dates
    )

    signals = pd.Series(
        [0] * 10 + [1] * 40 + [0] * 50,
        index=dates
    )

    return prices, signals


def test_execution_returns_data(sample_data):
    prices, signals = sample_data

    result = simulate_execution(
        prices,
        signals
    )

    assert not result.empty
    assert "Equity" in result.columns
    assert "Net Return" in result.columns


def test_execution_has_positive_equity(sample_data):
    prices, signals = sample_data

    result = simulate_execution(
        prices,
        signals
    )

    assert (result["Equity"] > 0).all()


def test_execution_costs_are_non_negative(sample_data):
    prices, signals = sample_data

    result = simulate_execution(
        prices,
        signals
    )

    assert (result["Total Trading Cost"] >= 0).all()


def test_execution_summary(sample_data):
    prices, signals = sample_data

    result = simulate_execution(
        prices,
        signals
    )

    summary = execution_summary(result)

    assert "Final Equity" in summary
    assert "Total Trading Costs" in summary
    assert summary["Final Equity"] > 0


def test_invalid_capital(sample_data):
    prices, signals = sample_data

    with pytest.raises(ValueError):
        simulate_execution(
            prices,
            signals,
            initial_capital=-100
        )


def test_invalid_position_size(sample_data):
    prices, signals = sample_data

    with pytest.raises(ValueError):
        simulate_execution(
            prices,
            signals,
            position_size=1.5
        )


def test_invalid_signals(sample_data):
    prices, signals = sample_data

    signals.iloc[0] = 5

    with pytest.raises(ValueError):
        simulate_execution(
            prices,
            signals
        )


def test_negative_prices(sample_data):
    prices, signals = sample_data

    prices.iloc[0] = -10

    with pytest.raises(ValueError):
        simulate_execution(
            prices,
            signals
        )
