
import numpy as np
import pandas as pd


def calculate_rolling_metrics(
    returns,
    window=63,
    periods_per_year=252,
    risk_free_rate=0.02
):
    if not isinstance(returns, pd.Series):
        raise TypeError("Returns must be a pandas Series.")

    if returns.empty:
        raise ValueError("Returns are empty.")

    if window <= 1:
        raise ValueError("Window must be greater than 1.")

    if len(returns) < window:
        raise ValueError("Not enough observations for the selected window.")

    if returns.isna().any():
        raise ValueError("Returns contain missing values.")

    if not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Returns contain infinite values.")

    if (returns <= -1).any():
        raise ValueError("Returns cannot be less than or equal to -100%.")

    if periods_per_year <= 0:
        raise ValueError("Periods per year must be positive.")

    daily_risk_free_rate = (
        (1 + risk_free_rate) ** (1 / periods_per_year) - 1
    )

    rolling_return = returns.rolling(window).apply(
        lambda x: np.prod(1 + x) - 1,
        raw=True
    )

    rolling_annualized_return = (
        (1 + rolling_return) ** (periods_per_year / window) - 1
    )

    rolling_volatility = (
        returns.rolling(window).std() * np.sqrt(periods_per_year)
    )

    rolling_sharpe = (
        (returns.rolling(window).mean() - daily_risk_free_rate)
        / returns.rolling(window).std()
        * np.sqrt(periods_per_year)
    )

    rolling_win_rate = (
        returns.gt(0).rolling(window).mean()
    )

    def calculate_window_drawdown(values):
        equity = np.cumprod(1 + values)
        running_max = np.maximum.accumulate(equity)
        drawdowns = equity / running_max - 1
        return np.min(drawdowns)

    rolling_max_drawdown = returns.rolling(window).apply(
        calculate_window_drawdown,
        raw=True
    )

    return pd.DataFrame({
        "Rolling Return": rolling_return,
        "Annualized Return": rolling_annualized_return,
        "Annualized Volatility": rolling_volatility,
        "Sharpe Ratio": rolling_sharpe,
        "Win Rate": rolling_win_rate,
        "Maximum Drawdown": rolling_max_drawdown
    })
