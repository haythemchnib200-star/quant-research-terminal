
import numpy as np
import pandas as pd
import pytest

from research.rolling_pairs import (
    generate_pairs_signals,
    rolling_pairs_analysis,
    backtest_rolling_pairs
)


def test_position_persistence():
    z_scores = pd.Series([
        0.0,
        -2.5,
        -1.5,
        -1.0,
        -0.3,
        0.0,
        2.5,
        1.0,
        0.2
    ])

    signals = generate_pairs_signals(z_scores)

    assert signals.tolist() == [
        0, 1, 1, 1, 0, 0, -1, -1, 0
    ]


def test_invalid_thresholds():
    with pytest.raises(ValueError):
        generate_pairs_signals(
            pd.Series([0, 1, 2]),
            entry_threshold=1,
            exit_threshold=2
        )


def test_rolling_pairs_analysis():
    np.random.seed(42)

    dates = pd.date_range(
        "2020-01-01",
        periods=300,
        freq="B"
    )

    common = np.random.normal(0, 0.01, 300)

    prices_a = pd.Series(
        100 * np.cumprod(1 + common),
        index=dates
    )

    prices_b = pd.Series(
        80 * np.cumprod(
            1 + common + np.random.normal(0, 0.002, 300)
        ),
        index=dates
    )

    result = rolling_pairs_analysis(
        prices_a,
        prices_b,
        window=100
    )

    assert not result.empty
    assert "Hedge Ratio" in result.columns
    assert "Z-Score" in result.columns
    assert "Signal" in result.columns


def test_rolling_pairs_backtest():
    np.random.seed(42)

    dates = pd.date_range(
        "2020-01-01",
        periods=300,
        freq="B"
    )

    returns = np.random.normal(0, 0.01, 300)

    prices_a = pd.Series(
        100 * np.cumprod(1 + returns),
        index=dates
    )

    prices_b = pd.Series(
        80 * np.cumprod(
            1 + returns + np.random.normal(0, 0.002, 300)
        ),
        index=dates
    )

    rolling = rolling_pairs_analysis(
        prices_a,
        prices_b,
        window=100
    )

    result = backtest_rolling_pairs(
        prices_a,
        prices_b,
        rolling
    )

    assert not result.empty
    assert "Equity" in result.columns
    assert np.isfinite(result["Equity"]).all()
    assert (result["Equity"] > 0).all()
