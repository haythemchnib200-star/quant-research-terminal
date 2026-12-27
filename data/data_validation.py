
import numpy as np
import pandas as pd


def validate_market_data(data):
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Market data must be a DataFrame.")

    if data.empty:
        raise ValueError("Market data is empty.")

    required_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if not isinstance(data.index, pd.DatetimeIndex):
        raise TypeError("Market data must have a DatetimeIndex.")

    if data.index.has_duplicates:
        raise ValueError("Duplicate dates detected.")

    if not data.index.is_monotonic_increasing:
        raise ValueError("Dates must be chronological.")

    numeric_data = data[required_columns].apply(
        pd.to_numeric,
        errors="coerce"
    )

    if numeric_data.isna().any().any():
        raise ValueError("Missing or non-numeric market values.")

    if not np.isfinite(numeric_data.to_numpy()).all():
        raise ValueError("Infinite values detected.")

    if (numeric_data[["Open", "High", "Low", "Close"]] <= 0).any().any():
        raise ValueError("Prices must be positive.")

    if (numeric_data["Volume"] < 0).any():
        raise ValueError("Volume cannot be negative.")

    if (
        numeric_data["High"]
        < numeric_data[["Open", "Close", "Low"]].max(axis=1)
    ).any():
        raise ValueError("Invalid high prices detected.")

    if (
        numeric_data["Low"]
        > numeric_data[["Open", "Close", "High"]].min(axis=1)
    ).any():
        raise ValueError("Invalid low prices detected.")

    return True


def clean_market_data(data):
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Market data must be a DataFrame.")

    cleaned = data.copy()

    if not isinstance(cleaned.index, pd.DatetimeIndex):
        raise TypeError("Market data must have a DatetimeIndex.")

    cleaned = cleaned.sort_index()

    cleaned = cleaned.loc[
        ~cleaned.index.duplicated(keep="last")
    ]

    required_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]

    cleaned = cleaned.dropna(
        subset=[
            column
            for column in required_columns
            if column in cleaned.columns
        ]
    )

    if "Close" in cleaned.columns:
        cleaned["Return"] = cleaned["Close"].pct_change(
            fill_method=None
        )

    validate_market_data(cleaned)

    return cleaned


def market_data_report(data):
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Market data must be a DataFrame.")

    return {
        "Rows": len(data),
        "Columns": len(data.columns),
        "Missing Values": int(data.isna().sum().sum()),
        "Duplicate Dates": int(data.index.duplicated().sum()),
        "Start Date": str(data.index.min()),
        "End Date": str(data.index.max()),
        "Memory Usage (KB)": round(
            data.memory_usage(deep=True).sum() / 1024,
            2
        )
    }
