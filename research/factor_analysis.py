
import numpy as np
import pandas as pd
import statsmodels.api as sm


def calculate_factor_exposures(
    asset_prices,
    factor_prices
):
    if asset_prices.empty or factor_prices.empty:
        raise ValueError("Price data cannot be empty.")

    if isinstance(asset_prices, pd.DataFrame):
        if asset_prices.shape[1] != 1:
            raise ValueError("Asset prices must contain one column.")
        asset_prices = asset_prices.iloc[:, 0]

    if not isinstance(asset_prices, pd.Series):
        raise TypeError("Asset prices must be a Series or one-column DataFrame.")

    if not isinstance(factor_prices, pd.DataFrame):
        raise TypeError("Factor prices must be a DataFrame.")

    if factor_prices.shape[1] == 0:
        raise ValueError("At least one factor is required.")

    if not asset_prices.index.is_unique:
        raise ValueError("Asset price dates must be unique.")

    if not factor_prices.index.is_unique:
        raise ValueError("Factor price dates must be unique.")

    asset_returns = asset_prices.pct_change(fill_method=None)

    factor_returns = factor_prices.pct_change(fill_method=None)

    combined = pd.concat(
        [
            asset_returns.rename("Asset"),
            factor_returns
        ],
        axis=1
    ).dropna()

    if len(combined) <= len(factor_prices.columns) + 1:
        raise ValueError("Not enough overlapping observations for regression.")

    if not np.isfinite(combined.to_numpy()).all():
        raise ValueError("Returns contain infinite values.")

    X = sm.add_constant(
        combined[factor_prices.columns]
    )

    y = combined["Asset"]

    model = sm.OLS(y, X).fit()

    exposures = model.params.drop("const")

    return {
        "Alpha": model.params["const"] * 252,
        "Factor Exposures": exposures,
        "R-Squared": model.rsquared,
        "Adjusted R-Squared": model.rsquared_adj,
        "Residual Volatility": model.resid.std() * np.sqrt(252),
        "P-Values": model.pvalues,
        "Regression Summary": model.summary()
    }
