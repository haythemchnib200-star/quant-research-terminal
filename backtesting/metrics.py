
import numpy as np
import pandas as pd


def calculate_backtest_metrics(backtest_data):
    returns = backtest_data["Strategy Return"].dropna()
    equity = backtest_data["Strategy Equity"]

    if len(returns) == 0:
        raise ValueError("No strategy returns available.")

    total_return = equity.iloc[-1] - 1

    periods_per_year = 252

    annualized_return = (
        (1 + total_return) ** (periods_per_year / len(returns)) - 1
    )

    annualized_volatility = returns.std() * np.sqrt(periods_per_year)

    sharpe_ratio = (
        annualized_return / annualized_volatility
        if annualized_volatility > 0 else np.nan
    )

    running_max = equity.cummax()
    drawdowns = equity / running_max - 1
    max_drawdown = drawdowns.min()

    active_returns = returns[returns != 0]

    win_rate = (
        (active_returns > 0).mean()
        if len(active_returns) > 0 else np.nan
    )

    positions = backtest_data["Position"].fillna(0)

    trades = (
        (positions == 1) &
        (positions.shift(1).fillna(0) == 0)
    ).sum()

    return {
        "Total Return": total_return,
        "Annualized Return": annualized_return,
        "Annualized Volatility": annualized_volatility,
        "Sharpe Ratio": sharpe_ratio,
        "Maximum Drawdown": max_drawdown,
        "Win Rate": win_rate,
        "Number of Trades": int(trades)
    }
