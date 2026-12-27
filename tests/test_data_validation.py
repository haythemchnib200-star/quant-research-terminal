
import pandas as pd
import pytest

from data.data_validation import (
    validate_market_data,
    clean_market_data,
    market_data_report
)


@pytest.fixture
def sample_data():
    dates = pd.date_range(
        "2024-01-01",
        periods=5,
        freq="B"
    )

    return pd.DataFrame({
        "Open": [100, 101, 102, 103, 104],
        "High": [102, 103, 104, 105, 106],
        "Low": [99, 100, 101, 102, 103],
        "Close": [101, 102, 103, 104, 105],
        "Volume": [1000, 1200, 1100, 1300, 1400]
    }, index=dates)


def test_valid_market_data(sample_data):
    assert validate_market_data(sample_data)


def test_empty_data():
    with pytest.raises(ValueError):
        validate_market_data(pd.DataFrame())


def test_missing_columns(sample_data):
    sample_data = sample_data.drop(columns=["Volume"])

    with pytest.raises(ValueError):
        validate_market_data(sample_data)


def test_duplicate_dates(sample_data):
    sample_data = pd.concat([
        sample_data,
        sample_data.iloc[[0]]
    ]).sort_index()

    with pytest.raises(ValueError):
        validate_market_data(sample_data)


def test_invalid_high(sample_data):
    sample_data.loc[
        sample_data.index[0],
        "High"
    ] = 90

    with pytest.raises(ValueError):
        validate_market_data(sample_data)


def test_negative_volume(sample_data):
    sample_data.iloc[0, 4] = -100

    with pytest.raises(ValueError):
        validate_market_data(sample_data)


def test_clean_market_data(sample_data):
    cleaned = clean_market_data(sample_data)

    assert cleaned.index.is_monotonic_increasing
    assert "Return" in cleaned.columns


def test_market_data_report(sample_data):
    report = market_data_report(sample_data)

    assert report["Rows"] == 5
    assert report["Missing Values"] == 0
    assert report["Duplicate Dates"] == 0
