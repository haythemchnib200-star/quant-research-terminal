
import numpy as np
import pandas as pd


def calculate_max_drawdown(returns):
    returns = returns.dropna()

    cumulative_returns = (1 + returns).cumprod()

    running_maximum = cumulative_returns.cummax()

    drawdowns = (
        cumulative_returns / running_maximum
    ) - 1

    return drawdowns.min()


def calculate_var(returns, confidence_level=0.95):
    returns = returns.dropna()

    if len(returns) == 0:
        raise ValueError("No returns available.")

    if not 0 < confidence_level < 1:
        raise ValueError("Confidence level must be between 0 and 1.")

    return -returns.quantile(1 - confidence_level)


def calculate_cvar(returns, confidence_level=0.95):
    returns = returns.dropna()

    if len(returns) == 0:
        raise ValueError("No returns available.")

    if not 0 < confidence_level < 1:
        raise ValueError("Confidence level must be between 0 and 1.")

    var_threshold = returns.quantile(1 - confidence_level)

    tail_returns = returns[returns <= var_threshold]

    if tail_returns.empty:
        raise ValueError("Not enough observations to calculate CVaR.")

    return -tail_returns.mean()
