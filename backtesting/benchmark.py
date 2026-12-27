
import numpy as np
import pandas as pd


def compare_with_benchmark(
    strategy_returns,
    benchmark_prices,
    periods_per_year=252
):
    benchmark_returns = benchmark_prices.pct_change(
        fill_method=None
    )

    combined = pd.concat(
        [
            strategy_returns.rename("Strategy"),
            benchmark_returns.rename("Benchmark")
        ],
        axis=1
    ).dropna()

    if len(combined) < 2:
        raise ValueError("Not enough overlapping observations.")

    strategy = combined["Strategy"]
    benchmark = combined["Benchmark"]

    strategy_equity = (1 + strategy).cumprod()
    benchmark_equity = (1 + benchmark).cumprod()

    strategy_total_return = strategy_equity.iloc[-1] - 1
    benchmark_total_return = benchmark_equity.iloc[-1] - 1

    strategy_volatility = (
        strategy.std() * np.sqrt(periods_per_year)
    )

    benchmark_volatility = (
        benchmark.std() * np.sqrt(periods_per_year)
    )

    strategy_sharpe = (
        strategy.mean() / strategy.std() * np.sqrt(periods_per_year)
        if strategy.std() > 0 else np.nan
    )

    benchmark_sharpe = (
        benchmark.mean() / benchmark.std() * np.sqrt(periods_per_year)
        if benchmark.std() > 0 else np.nan
    )

    active_returns = strategy - benchmark

    tracking_error = (
        active_returns.std() * np.sqrt(periods_per_year)
    )

    information_ratio = (
        active_returns.mean() / active_returns.std()
        * np.sqrt(periods_per_year)
        if active_returns.std() > 0 else np.nan
    )

    strategy_drawdown = (
        strategy_equity / strategy_equity.cummax() - 1
    )

    benchmark_drawdown = (
        benchmark_equity / benchmark_equity.cummax() - 1
    )

    return {
        "Comparison": pd.DataFrame({
            "Metric": [
                "Total Return",
                "Annualized Volatility",
                "Sharpe Ratio",
                "Maximum Drawdown"
            ],
            "Strategy": [
                strategy_total_return,
                strategy_volatility,
                strategy_sharpe,
                strategy_drawdown.min()
            ],
            "Benchmark": [
                benchmark_total_return,
                benchmark_volatility,
                benchmark_sharpe,
                benchmark_drawdown.min()
            ]
        }),
        "Strategy Equity": strategy_equity,
        "Benchmark Equity": benchmark_equity,
        "Excess Return": strategy_total_return - benchmark_total_return,
        "Tracking Error": tracking_error,
        "Information Ratio": information_ratio
    }
