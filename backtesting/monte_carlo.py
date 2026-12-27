
import numpy as np
import pandas as pd


def monte_carlo_simulation(
    returns,
    simulations=1000,
    forecast_days=252,
    initial_capital=10000,
    random_seed=42
):
    if not isinstance(returns, pd.Series):
        raise TypeError("Returns must be a pandas Series.")

    returns = returns.dropna()

    if len(returns) < 2:
        raise ValueError("Not enough historical returns.")

    if not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Returns contain infinite values.")

    if (returns <= -1).any():
        raise ValueError("Returns cannot be less than or equal to -100%.")

    if simulations <= 0 or forecast_days <= 0:
        raise ValueError("Simulations and forecast days must be positive.")

    if initial_capital <= 0:
        raise ValueError("Initial capital must be positive.")

    rng = np.random.default_rng(random_seed)

    historical_returns = returns.to_numpy()

    simulated_returns = rng.choice(
        historical_returns,
        size=(forecast_days, simulations),
        replace=True
    )

    simulated_equity = initial_capital * np.cumprod(
        1 + simulated_returns,
        axis=0
    )

    initial_row = np.full(
        (1, simulations),
        initial_capital
    )

    equity_curves = np.vstack([
        initial_row,
        simulated_equity
    ])

    final_values = equity_curves[-1, :]

    drawdowns = (
        equity_curves /
        np.maximum.accumulate(equity_curves, axis=0)
    ) - 1

    maximum_drawdowns = drawdowns.min(axis=0)

    summary = {
        "Initial Capital": initial_capital,
        "Mean Final Value": np.mean(final_values),
        "Median Final Value": np.median(final_values),
        "Best Final Value": np.max(final_values),
        "Worst Final Value": np.min(final_values),
        "Probability of Loss": np.mean(
            final_values < initial_capital
        ),
        "Mean Maximum Drawdown": np.mean(maximum_drawdowns),
        "Worst Maximum Drawdown": np.min(maximum_drawdowns)
    }

    equity_df = pd.DataFrame(equity_curves)

    return {
        "Equity Curves": equity_df,
        "Final Values": pd.Series(final_values),
        "Maximum Drawdowns": pd.Series(maximum_drawdowns),
        "Summary": summary
    }
