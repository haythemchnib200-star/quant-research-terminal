
import yfinance as yf
import pandas as pd
import streamlit as st

from data.data_validation import validate_market_data


@st.cache_data(ttl=900)
def get_stock_data(symbol, period="1y", interval="1d"):

    if not symbol or not symbol.strip():
        raise ValueError("Please enter a stock ticker.")

    symbol = symbol.strip().upper()

    stock = yf.Ticker(symbol)

    data = stock.history(
        period=period,
        interval=interval
    )

    if data.empty:
        raise ValueError(
            f"No market data found for {symbol}."
        )

    required_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    data = data.dropna(
        subset=required_columns
    ).copy()

    validate_market_data(data)

    data["Return"] = data["Close"].pct_change(
        fill_method=None
    )

    return data
