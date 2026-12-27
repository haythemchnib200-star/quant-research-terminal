
import streamlit as st
import plotly.express as px
import pandas as pd
from research.risk_decomposition import calculate_risk_decomposition
from data.market_data import get_stock_data
from research.stress_testing import (
    stress_test_portfolio,
    historical_stress_test
)
from research.pairs_trading import (
    analyze_pair,
    backtest_pairs_strategy
)
from research.rolling_pairs import (
    rolling_pairs_analysis,
    backtest_rolling_pairs
)
from backtesting.validation import validate_strategy
from backtesting.robustness import parameter_sensitivity
from backtesting.walk_forward import rolling_walk_forward
from backtesting.adaptive_walk_forward import adaptive_walk_forward
from backtesting.benchmark import compare_with_benchmark
from backtesting.engine import moving_average_strategy
from backtesting.rolling_analysis import calculate_rolling_metrics
from backtesting.monte_carlo import monte_carlo_simulation
from research.attribution import calculate_performance_attribution
from research.factor_analysis import calculate_factor_exposures

st.set_page_config(
    page_title="DA QUANT",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("DA QUANT")
st.caption("Quantitative research, strategy testing and portfolio analysis")


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
with st.sidebar:

    st.title("📈 Quant Terminal")

    st.caption("QUANTITATIVE RESEARCH PLATFORM")

    st.divider()

    # Shared inputs used by the single-asset research tabs.
    ticker = st.text_input(
        "Primary Asset Ticker",
        value="AAPL",
        key="global_ticker"
    ).strip().upper()

    period = st.selectbox(
        "Historical Data Period",
        options=["6mo", "1y", "2y", "5y", "10y", "max"],
        index=3,
        key="global_period"
    )

    st.divider()

    st.markdown("### Research Modules")

    st.markdown(
        """
        - Portfolio Research
        - Strategy Backtesting
        - Risk Analytics
        - Statistical Research
        - Trading Strategies
        """
    )

    st.divider()

    st.caption("Version 1.0.0")


# --------------------------------------------------
# DASHBOARD TABS
# --------------------------------------------------

tabs = st.tabs([
    "Strategy Validation",
    "Parameter Sensitivity",
    "Walk-Forward",
    "Adaptive Optimization",
    "Benchmark Comparison",
    "Portfolio Attribution",
    "Rolling Performance",
    "Monte Carlo Simulation",
    "Stress Testing",
    "Risk Decomposition",
    "Factor Analysis",
    "Pairs Trading",
    "Rolling Pairs",
])


# --------------------------------------------------
# TAB 1: STRATEGY VALIDATION
# --------------------------------------------------

with tabs[0]:

    st.header("Strategy Validation")

    short_window = st.number_input(
        "Short Moving Average",
        min_value=2,
        max_value=200,
        value=20
    )

    long_window = st.number_input(
        "Long Moving Average",
        min_value=3,
        max_value=300,
        value=50
    )

    if st.button("Run Strategy Validation"):

        try:
            data = get_stock_data(ticker, period=period)

            results = validate_strategy(
                data["Close"],
                short_window=int(short_window),
                long_window=int(long_window)
            )

            st.subheader("Training Metrics")
            st.json(results["Training Metrics"])

            st.subheader("Testing Metrics")
            st.json(results["Testing Metrics"])

            st.subheader("Training Equity Curve")

            st.line_chart(
                results["Training Backtest"]["Strategy Equity"]
            )

            st.subheader("Testing Equity Curve")

            st.line_chart(
                results["Testing Backtest"]["Strategy Equity"]
            )

        except Exception as error:
            st.error(f"Validation failed: {error}")


# --------------------------------------------------
# TAB 2: PARAMETER SENSITIVITY
# --------------------------------------------------

with tabs[1]:

    st.header("Parameter Sensitivity Analysis")

    if st.button("Run Parameter Sensitivity"):

        try:
            data = get_stock_data(ticker, period=period)

            results = parameter_sensitivity(
                data["Close"]
            )

            st.subheader("Parameter Results")

            st.dataframe(
                results,
                use_container_width=True
            )

            st.subheader("Sharpe Ratio Heatmap")

            heatmap_data = results.pivot(
                index="Short MA",
                columns="Long MA",
                values="Sharpe Ratio"
            )

            figure = px.imshow(
                heatmap_data,
                labels={
                    "x": "Long Moving Average",
                    "y": "Short Moving Average",
                    "color": "Sharpe Ratio"
                },
                aspect="auto",
                color_continuous_scale="RdYlGn"
            )

            st.plotly_chart(
                figure,
                use_container_width=True
            )

        except Exception as error:
            st.error(f"Sensitivity analysis failed: {error}")


# --------------------------------------------------
# TAB 3: WALK-FORWARD
# --------------------------------------------------

with tabs[2]:

    st.header("Rolling Walk-Forward Analysis")

    train_size = st.number_input(
        "Training Window",
        min_value=100,
        max_value=1500,
        value=504
    )

    test_size = st.number_input(
        "Testing Window",
        min_value=20,
        max_value=500,
        value=126
    )

    if st.button("Run Walk-Forward Analysis"):

        try:
            data = get_stock_data(ticker, period=period)

            results = rolling_walk_forward(
                data["Close"],
                train_size=int(train_size),
                test_size=int(test_size)
            )

            st.metric(
                "Number of Folds",
                results["Number of Folds"]
            )

            st.subheader("Fold Results")

            st.dataframe(
                results["Fold Results"],
                use_container_width=True
            )

            st.subheader("Combined Equity Curve")

            st.line_chart(
                results["Combined Equity"]
            )

        except Exception as error:
            st.error(f"Walk-forward analysis failed: {error}")


# --------------------------------------------------
# TAB 4: ADAPTIVE OPTIMIZATION
# --------------------------------------------------

with tabs[3]:

    st.header("Adaptive Walk-Forward Optimization")

    adaptive_train = st.number_input(
        "Optimization Training Window",
        min_value=150,
        max_value=1500,
        value=504
    )

    adaptive_test = st.number_input(
        "Out-of-Sample Testing Window",
        min_value=20,
        max_value=500,
        value=126
    )

    if st.button("Run Adaptive Optimization"):

        try:
            data = get_stock_data(ticker, period=period)

            results = adaptive_walk_forward(
                data["Close"],
                train_size=int(adaptive_train),
                test_size=int(adaptive_test)
            )

            st.metric(
                "Number of Folds",
                results["Number of Folds"]
            )

            st.subheader("Optimization Results")

            st.dataframe(
                results["Fold Results"],
                use_container_width=True
            )

            st.subheader("Out-of-Sample Equity Curve")

            st.line_chart(
                results["Combined Equity"]
            )

        except Exception as error:
            st.error(f"Adaptive optimization failed: {error}")


# --------------------------------------------------
# TAB 5: BENCHMARK COMPARISON
# --------------------------------------------------

with tabs[4]:

    st.header("Benchmark Comparison")

    benchmark_ticker = st.text_input(
        "Benchmark Ticker",
        value="SPY"
    ).strip().upper()

    if st.button("Compare Against Benchmark"):

        try:
            stock_data = get_stock_data(
                ticker,
                period=period
            )

            benchmark_data = get_stock_data(
                benchmark_ticker,
                period=period
            )

            strategy = moving_average_strategy(
                stock_data["Close"]
            )

            results = compare_with_benchmark(
                strategy["Strategy Return"],
                benchmark_data["Close"]
            )

            st.subheader("Performance Comparison")

            st.dataframe(
                results["Comparison"],
                use_container_width=True
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Excess Return",
                f"{results['Excess Return']:.2%}"
            )

            col2.metric(
                "Tracking Error",
                f"{results['Tracking Error']:.2%}"
            )

            col3.metric(
                "Information Ratio",
                f"{results['Information Ratio']:.3f}"
            )

            equity_comparison = pd.concat(
                [
                    results["Strategy Equity"].rename("Strategy"),
                    results["Benchmark Equity"].rename("Benchmark")
                ],
                axis=1
            )

            st.subheader("Equity Curve Comparison")

            st.line_chart(equity_comparison)

        except Exception as error:
            st.error(f"Benchmark comparison failed: {error}")


# --------------------------------------------------
# TAB 6: PORTFOLIO ATTRIBUTION
# --------------------------------------------------

with tabs[5]:

    st.header("Portfolio Performance Attribution")

    st.write(
        "Measure how much each asset contributes to total portfolio performance."
    )

    assets_input = st.text_input(
        "Portfolio Tickers",
        value="AAPL, MSFT, NVDA"
    )

    assets = list(dict.fromkeys(
        item.strip().upper()
        for item in assets_input.split(",")
        if item.strip()
    ))

    if assets:

        st.subheader("Portfolio Weights")

        weights = []

        default_weight = round(100.0 / len(assets), 2)

        for asset in assets:

            weight = st.number_input(
                f"{asset} Weight (%)",
                min_value=0.0,
                max_value=100.0,
                value=default_weight,
                step=1.0,
                key=f"weight_{asset}"
            )

            weights.append(weight / 100.0)

        if st.button("Calculate Portfolio Attribution"):

            try:
                if not abs(sum(weights) - 1.0) < 0.0001:
                    st.error("Portfolio weights must add up to 100%.")

                else:

                    price_data = {}

                    for asset in assets:

                        asset_data = get_stock_data(
                            asset,
                            period=period
                        )

                        price_data[asset] = asset_data["Close"]

                    prices = pd.DataFrame(price_data).dropna()

                    results = calculate_performance_attribution(
                        prices,
                        weights
                    )

                    attribution = results["Attribution"]

                    st.metric(
                        "Portfolio Total Return",
                        f"{results['Portfolio Total Return']:.2%}"
                    )

                    st.subheader("Attribution Results")

                    st.dataframe(
                        attribution.style.format({
                            "Weight": "{:.2%}",
                            "Asset Return": "{:.2%}",
                            "Contribution": "{:.2%}",
                            "Contribution (%)": "{:.2f}%"
                        }),
                        use_container_width=True
                    )

                    st.subheader("Asset Contributions")

                    contribution_chart = px.bar(
                        attribution.reset_index(),
                        x="index",
                        y="Contribution",
                        title="Contribution to Portfolio Return",
                        labels={
                            "index": "Asset",
                            "Contribution": "Contribution"
                        }
                    )

                    st.plotly_chart(
                        contribution_chart,
                        use_container_width=True
                    )

                    st.subheader("Portfolio Allocation")

                    allocation_chart = px.pie(
                        attribution.reset_index(),
                        names="index",
                        values="Weight",
                        title="Portfolio Weights"
                    )

                    st.plotly_chart(
                        allocation_chart,
                        use_container_width=True
                    )

                    strongest = attribution["Contribution"].idxmax()
                    weakest = attribution["Contribution"].idxmin()

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Strongest Contributor",
                        strongest
                    )

                    col2.metric(
                        "Weakest Contributor",
                        weakest
                    )

            except Exception as error:
                st.error(f"Attribution failed: {error}")

    else:
        st.warning("Enter at least one valid ticker.")


# --------------------------------------------------
# TAB 7: ROLLING PERFORMANCE
# --------------------------------------------------

with tabs[6]:

    st.header("Rolling Performance Analysis")

    st.write(
        "Analyze how your strategy's performance changes over time."
    )

    rolling_window = st.slider(
        "Rolling Window (Trading Days)",
        min_value=20,
        max_value=252,
        value=63,
        step=1
    )

    if st.button("Calculate Rolling Performance"):

        try:
            data = get_stock_data(
                ticker,
                period=period
            )

            backtest = moving_average_strategy(
                data["Close"]
            )

            strategy_returns = backtest["Strategy Return"].dropna()

            rolling_metrics = calculate_rolling_metrics(
                strategy_returns,
                window=rolling_window
            )

            valid_metrics = rolling_metrics.dropna()

            if valid_metrics.empty:
                st.warning("Not enough data for rolling analysis.")

            else:

                st.subheader("Latest Rolling Metrics")

                latest = valid_metrics.iloc[-1]

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Annualized Return",
                    f"{latest['Annualized Return']:.2%}"
                )

                col2.metric(
                    "Annualized Volatility",
                    f"{latest['Annualized Volatility']:.2%}"
                )

                col3.metric(
                    "Sharpe Ratio",
                    f"{latest['Sharpe Ratio']:.3f}"
                )

                col4, col5, col6 = st.columns(3)

                col4.metric(
                    "Rolling Return",
                    f"{latest['Rolling Return']:.2%}"
                )

                col5.metric(
                    "Win Rate",
                    f"{latest['Win Rate']:.2%}"
                )

                col6.metric(
                    "Maximum Drawdown",
                    f"{latest['Maximum Drawdown']:.2%}"
                )

                st.subheader("Rolling Metrics Table")

                st.dataframe(
                    valid_metrics,
                    use_container_width=True
                )

                st.subheader("Rolling Sharpe Ratio")

                st.line_chart(
                    valid_metrics["Sharpe Ratio"]
                )

                st.subheader("Rolling Annualized Return")

                st.line_chart(
                    valid_metrics["Annualized Return"]
                )

                st.subheader("Rolling Volatility")

                st.line_chart(
                    valid_metrics["Annualized Volatility"]
                )

                st.subheader("Rolling Maximum Drawdown")

                st.line_chart(
                    valid_metrics["Maximum Drawdown"]
                )

        except Exception as error:
            st.error(f"Rolling analysis failed: {error}")

# --------------------------------------------------
# TAB 8: MONTE CARLO SIMULATION
# --------------------------------------------------

with tabs[7]:

    st.header("Monte Carlo Simulation")

    st.write(
        "Generate possible future equity curves by randomly "
        "sampling historical strategy returns."
    )

    simulations = st.number_input(
        "Number of Simulations",
        min_value=100,
        max_value=10000,
        value=1000,
        step=100
    )

    forecast_days = st.number_input(
        "Forecast Horizon (Trading Days)",
        min_value=20,
        max_value=1000,
        value=252,
        step=20
    )

    initial_capital = st.number_input(
        "Initial Capital",
        min_value=100.0,
        value=10000.0,
        step=1000.0
    )

    if st.button("Run Monte Carlo Simulation"):

        try:
            data = get_stock_data(
                ticker,
                period=period
            )

            backtest = moving_average_strategy(
                data["Close"]
            )

            strategy_returns = backtest[
                "Strategy Return"
            ].dropna()

            results = monte_carlo_simulation(
                strategy_returns,
                simulations=int(simulations),
                forecast_days=int(forecast_days),
                initial_capital=float(initial_capital)
            )

            summary = results["Summary"]

            st.subheader("Simulation Results")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Mean Final Value",
                f"${summary['Mean Final Value']:,.2f}"
            )

            col2.metric(
                "Median Final Value",
                f"${summary['Median Final Value']:,.2f}"
            )

            col3.metric(
                "Probability of Loss",
                f"{summary['Probability of Loss']:.2%}"
            )

            col4, col5, col6 = st.columns(3)

            col4.metric(
                "Best Final Value",
                f"${summary['Best Final Value']:,.2f}"
            )

            col5.metric(
                "Worst Final Value",
                f"${summary['Worst Final Value']:,.2f}"
            )

            col6.metric(
                "Mean Maximum Drawdown",
                f"{summary['Mean Maximum Drawdown']:.2%}"
            )

            st.subheader("Simulated Equity Curves")

            equity_curves = results["Equity Curves"]

            figure = px.line(
                equity_curves,
                title="Monte Carlo Equity Simulations",
                labels={
                    "index": "Trading Days",
                    "value": "Portfolio Value"
                }
            )

            st.plotly_chart(
                figure,
                use_container_width=True
            )

            st.subheader("Final Portfolio Value Distribution")

            distribution = px.histogram(
                results["Final Values"],
                nbins=50,
                title="Distribution of Final Portfolio Values",
                labels={
                    "value": "Final Portfolio Value"
                }
            )

            st.plotly_chart(
                distribution,
                use_container_width=True
            )

            st.subheader("Maximum Drawdown Distribution")

            drawdown_chart = px.histogram(
                results["Maximum Drawdowns"],
                nbins=50,
                title="Distribution of Maximum Drawdowns"
            )

            st.plotly_chart(
                drawdown_chart,
                use_container_width=True
            )

            st.subheader("Complete Simulation Summary")

            st.json(summary)

        except Exception as error:
            st.error(f"Monte Carlo simulation failed: {error}")

# --------------------------------------------------
# TAB 9: STRESS TESTING
# --------------------------------------------------

with tabs[8]:

    st.header("Portfolio Stress Testing")

    st.write(
        "Evaluate portfolio performance under hypothetical "
        "market shocks and historical worst-case periods."
    )

    assets_input = st.text_input(
        "Stress Test Portfolio Tickers",
        value="AAPL, MSFT, NVDA",
        key="stress_assets"
    )

    assets = list(dict.fromkeys(
        item.strip().upper()
        for item in assets_input.split(",")
        if item.strip()
    ))

    if assets:

        st.subheader("Portfolio Weights")

        weights = []

        default_weight = round(100.0 / len(assets), 2)

        for asset in assets:

            weight = st.number_input(
                f"{asset} Weight (%)",
                min_value=0.0,
                max_value=100.0,
                value=default_weight,
                step=1.0,
                key=f"stress_weight_{asset}"
            )

            weights.append(weight / 100.0)

        st.subheader("Custom Scenario")

        custom_shock = st.slider(
            "Custom Market Shock (%)",
            min_value=-100,
            max_value=0,
            value=-25
        )

        if st.button("Run Stress Tests"):

            try:

                if not abs(sum(weights) - 1.0) < 0.0001:
                    st.error("Portfolio weights must add up to 100%.")

                else:

                    price_data = {}

                    for asset in assets:

                        asset_data = get_stock_data(
                            asset,
                            period=period
                        )

                        price_data[asset] = asset_data["Close"]

                    prices = pd.DataFrame(
                        price_data
                    ).dropna()

                    scenarios = {
                        "Moderate Correction": -0.10,
                        "Market Crash": -0.20,
                        "Severe Crash": -0.35,
                        "Extreme Crash": -0.50,
                        "Custom Scenario": custom_shock / 100
                    }

                    results = stress_test_portfolio(
                        prices,
                        weights,
                        scenarios
                    )

                    st.subheader("Hypothetical Scenario Results")

                    st.dataframe(
                        results.style.format({
                            "Market Shock": "{:.2%}",
                            "Portfolio Return": "{:.2%}",
                            "Portfolio Loss": "{:.2%}"
                        }),
                        use_container_width=True
                    )

                    st.subheader("Scenario Losses")

                    figure = px.bar(
                        results,
                        x="Scenario",
                        y="Portfolio Loss",
                        title="Portfolio Loss Under Different Scenarios",
                        labels={
                            "Portfolio Loss": "Portfolio Loss"
                        }
                    )

                    st.plotly_chart(
                        figure,
                        use_container_width=True
                    )

                    st.subheader("Historical Stress Analysis")

                    historical = historical_stress_test(
                        prices,
                        weights
                    )

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Worst Historical Day",
                        f"{historical['Worst Daily Return']:.2%}"
                    )

                    col2.metric(
                        "Worst Five-Day Return",
                        f"{historical['Worst Five-Day Cumulative Return']:.2%}"
                    )

                    st.write(
                        "Worst historical date:",
                        historical["Worst Day"]
                    )

                    st.write("Worst Five Trading Days")

                    st.dataframe(
                        historical["Worst Five Trading Days"].to_frame(
                            "Portfolio Return"
                        ),
                        use_container_width=True
                    )

            except Exception as error:
                st.error(f"Stress testing failed: {error}")

    else:
        st.warning("Enter at least one ticker.")

# --------------------------------------------------
# TAB 10: RISK DECOMPOSITION
# --------------------------------------------------

with tabs[9]:

    st.header("Portfolio Risk Decomposition")

    st.write(
        "Measure how much each asset contributes to total "
        "portfolio volatility."
    )

    assets_input = st.text_input(
        "Risk Analysis Tickers",
        value="AAPL, MSFT, NVDA",
        key="risk_decomposition_assets"
    )

    assets = list(dict.fromkeys(
        item.strip().upper()
        for item in assets_input.split(",")
        if item.strip()
    ))

    if assets:

        st.subheader("Portfolio Weights")

        weights = []

        default_weight = round(100.0 / len(assets), 2)

        for asset in assets:

            weight = st.number_input(
                f"{asset} Weight (%)",
                min_value=0.0,
                max_value=100.0,
                value=default_weight,
                step=1.0,
                key=f"risk_decomposition_weight_{asset}"
            )

            weights.append(weight / 100.0)

        if st.button("Calculate Risk Decomposition"):

            try:

                if not abs(sum(weights) - 1.0) < 0.0001:
                    st.error("Portfolio weights must add up to 100%.")

                else:

                    price_data = {}

                    for asset in assets:

                        asset_data = get_stock_data(
                            asset,
                            period=period
                        )

                        price_data[asset] = asset_data["Close"]

                    prices = pd.DataFrame(price_data).dropna()

                    results = calculate_risk_decomposition(
                        prices,
                        weights
                    )

                    decomposition = results["Risk Decomposition"]

                    st.metric(
                        "Portfolio Annualized Volatility",
                        f"{results['Portfolio Volatility']:.2%}"
                    )

                    st.subheader("Risk Contribution Table")

                    st.dataframe(
                        decomposition.style.format({
                            "Weight": "{:.2%}",
                            "Individual Volatility": "{:.2%}",
                            "Marginal Contribution": "{:.2%}",
                            "Component Contribution": "{:.2%}",
                            "Risk Contribution (%)": "{:.2f}%"
                        }),
                        use_container_width=True
                    )

                    st.subheader("Risk Contribution by Asset")

                    figure = px.bar(
                        decomposition.reset_index(),
                        x="index",
                        y="Risk Contribution (%)",
                        title="Percentage of Portfolio Risk",
                        labels={
                            "index": "Asset",
                            "Risk Contribution (%)": "Risk Contribution (%)"
                        }
                    )

                    st.plotly_chart(
                        figure,
                        use_container_width=True
                    )

                    st.subheader("Individual Asset Volatility")

                    volatility_chart = px.bar(
                        decomposition.reset_index(),
                        x="index",
                        y="Individual Volatility",
                        title="Annualized Individual Volatility",
                        labels={
                            "index": "Asset",
                            "Individual Volatility": "Annualized Volatility"
                        }
                    )

                    st.plotly_chart(
                        volatility_chart,
                        use_container_width=True
                    )

                    st.subheader("Risk Contribution Consistency")

                    total_contribution = decomposition[
                        "Risk Contribution (%)"
                    ].sum()

                    st.metric(
                        "Total Risk Contribution",
                        f"{total_contribution:.2f}%"
                    )

            except Exception as error:
                st.error(f"Risk decomposition failed: {error}")

    else:
        st.warning("Enter at least one ticker.")

# --------------------------------------------------
# TAB 11: FACTOR ANALYSIS
# --------------------------------------------------

with tabs[10]:

    st.header("Factor Exposure Analysis")

    st.write(
        "Estimate how an asset's returns respond to different "
        "market factors using linear regression."
    )

    asset_ticker = st.text_input(
        "Asset Ticker",
        value=ticker,
        key="factor_asset"
    ).strip().upper()

    market_ticker = st.text_input(
        "Market Benchmark",
        value="SPY",
        key="factor_market"
    ).strip().upper()

    if st.button("Run Factor Analysis"):

        try:

            asset_data = get_stock_data(
                asset_ticker,
                period=period
            )

            market_data = get_stock_data(
                market_ticker,
                period=period
            )

            market_returns = market_data["Close"].pct_change(
                fill_method=None
            )

            # Momentum factor: rolling 20-day market return.
            momentum_factor = (
                (1 + market_returns)
                .rolling(20)
                .apply(lambda x: x.prod() - 1, raw=True)
            )

            # Volatility factor: change in rolling market volatility.
            market_volatility = (
                market_returns.rolling(20).std()
            )

            volatility_factor = market_volatility.pct_change(
                fill_method=None
            )

            factor_prices = pd.DataFrame({
                "Market": market_data["Close"],
                "Momentum": (1 + momentum_factor).cumprod(),
                "Volatility": (1 + volatility_factor.fillna(0)).cumprod()
            })

            results = calculate_factor_exposures(
                asset_data["Close"],
                factor_prices
            )

            st.subheader("Regression Results")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Annualized Alpha",
                f"{results['Alpha']:.2%}"
            )

            col2.metric(
                "R-Squared",
                f"{results['R-Squared']:.3f}"
            )

            col3.metric(
                "Residual Volatility",
                f"{results['Residual Volatility']:.2%}"
            )

            st.subheader("Factor Exposures")

            exposure_table = results[
                "Factor Exposures"
            ].to_frame("Beta")

            st.dataframe(
                exposure_table.style.format({
                    "Beta": "{:.4f}"
                }),
                use_container_width=True
            )

            st.subheader("Statistical Significance")

            p_values = results["P-Values"].to_frame("P-Value")

            st.dataframe(
                p_values.style.format({
                    "P-Value": "{:.4f}"
                }),
                use_container_width=True
            )

            st.subheader("Factor Exposure Chart")

            figure = px.bar(
                exposure_table.reset_index(),
                x="index",
                y="Beta",
                title="Estimated Factor Exposures",
                labels={
                    "index": "Factor",
                    "Beta": "Estimated Beta"
                }
            )

            st.plotly_chart(
                figure,
                use_container_width=True
            )

            st.subheader("Regression Summary")

            st.text(str(results["Regression Summary"]))

        except Exception as error:
            st.error(f"Factor analysis failed: {error}")

# --------------------------------------------------
# TAB 12: PAIRS TRADING
# --------------------------------------------------

with tabs[11]:

    st.header("Statistical Arbitrage — Pairs Trading")

    st.write(
        "Analyze two assets for correlation, cointegration, "
        "spread deviations and potential trading signals."
    )

    col1, col2 = st.columns(2)

    with col1:
        asset_a = st.text_input(
            "First Asset",
            value="KO",
            key="pairs_asset_a"
        ).strip().upper()

    with col2:
        asset_b = st.text_input(
            "Second Asset",
            value="PEP",
            key="pairs_asset_b"
        ).strip().upper()

    entry_threshold = st.slider(
        "Entry Z-Score",
        min_value=1.0,
        max_value=4.0,
        value=2.0,
        step=0.1
    )

    exit_threshold = st.slider(
        "Exit Z-Score",
        min_value=0.0,
        max_value=1.5,
        value=0.5,
        step=0.1
    )

    initial_capital = st.number_input(
        "Initial Capital",
        min_value=100.0,
        value=10000.0,
        step=1000.0,
        key="pairs_initial_capital"
    )

    if st.button("Analyze Trading Pair"):

        try:

            if asset_a == asset_b:
                st.error("Choose two different assets.")

            else:

                data_a = get_stock_data(
                    asset_a,
                    period=period
                )

                data_b = get_stock_data(
                    asset_b,
                    period=period
                )

                pair_results = analyze_pair(
                    data_a["Close"],
                    data_b["Close"],
                    entry_threshold=entry_threshold,
                    exit_threshold=exit_threshold
                )

                backtest = backtest_pairs_strategy(
                    pair_results,
                    initial_capital=initial_capital
                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Price Correlation",
                    f"{pair_results['Correlation']:.3f}"
                )

                col2.metric(
                    "Hedge Ratio",
                    f"{pair_results['Hedge Ratio']:.3f}"
                )

                col3.metric(
                    "Cointegration P-Value",
                    f"{pair_results['Cointegration P-Value']:.4f}"
                )

                if pair_results["Cointegration P-Value"] < 0.05:
                    st.success(
                        "Statistical evidence of cointegration at the 5% level."
                    )
                else:
                    st.warning(
                        "No statistically significant cointegration "
                        "at the 5% level."
                    )

                st.subheader("Spread")

                st.line_chart(pair_results["Spread"])

                st.subheader("Spread Z-Score")

                st.line_chart(pair_results["Z-Score"])

                st.subheader("Trading Signals")

                st.dataframe(
                    backtest.tail(20),
                    use_container_width=True
                )

                st.subheader("Backtest Equity Curve")

                st.line_chart(backtest["Equity"])

                total_return = (
                    backtest["Equity"].iloc[-1] / initial_capital
                ) - 1

                st.metric(
                    "Backtest Total Return",
                    f"{total_return:.2%}"
                )

                st.subheader("Signal Distribution")

                signal_counts = (
                    pair_results["Signals"]
                    .value_counts()
                    .rename(index={
                        -1: "Short Spread",
                        0: "No Position",
                        1: "Long Spread"
                    })
                )

                st.bar_chart(signal_counts)

        except Exception as error:
            st.error(f"Pairs trading analysis failed: {error}")

# --------------------------------------------------
# TAB 13: ROLLING PAIRS TRADING
# --------------------------------------------------

with tabs[12]:

    st.header("Rolling Pairs Trading")

    st.write(
        "Analyze pairs using historical rolling hedge ratios "
        "and test signals without using future prices."
    )

    col1, col2 = st.columns(2)

    with col1:
        asset_a = st.text_input(
            "First Asset",
            value="KO",
            key="rolling_pairs_a"
        ).strip().upper()

    with col2:
        asset_b = st.text_input(
            "Second Asset",
            value="PEP",
            key="rolling_pairs_b"
        ).strip().upper()

    window = st.number_input(
        "Rolling Window",
        min_value=60,
        max_value=500,
        value=126
    )

    entry_threshold = st.slider(
        "Entry Threshold",
        min_value=1.0,
        max_value=4.0,
        value=2.0,
        step=0.1,
        key="rolling_pairs_entry"
    )

    exit_threshold = st.slider(
        "Exit Threshold",
        min_value=0.0,
        max_value=1.5,
        value=0.5,
        step=0.1,
        key="rolling_pairs_exit"
    )

    initial_capital = st.number_input(
        "Initial Capital",
        min_value=100.0,
        value=10000.0,
        step=1000.0,
        key="rolling_pairs_capital"
    )

    if st.button("Run Rolling Pairs Analysis"):

        try:

            if asset_a == asset_b:
                st.error("Choose two different assets.")

            else:

                data_a = get_stock_data(
                    asset_a,
                    period=period
                )

                data_b = get_stock_data(
                    asset_b,
                    period=period
                )

                rolling_results = rolling_pairs_analysis(
                    data_a["Close"],
                    data_b["Close"],
                    window=int(window),
                    entry_threshold=entry_threshold,
                    exit_threshold=exit_threshold
                )

                backtest = backtest_rolling_pairs(
                    data_a["Close"],
                    data_b["Close"],
                    rolling_results,
                    initial_capital=initial_capital
                )

                total_return = (
                    backtest["Equity"].iloc[-1]
                    / initial_capital
                ) - 1

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Total Return",
                    f"{total_return:.2%}"
                )

                col2.metric(
                    "Final Capital",
                    f"${backtest['Equity'].iloc[-1]:,.2f}"
                )

                col3.metric(
                    "Number of Signals",
                    int((rolling_results["Signal"] != 0).sum())
                )

                st.subheader("Rolling Hedge Ratio")

                st.line_chart(
                    rolling_results["Hedge Ratio"]
                )

                st.subheader("Rolling Spread")

                st.line_chart(
                    rolling_results["Spread"]
                )

                st.subheader("Rolling Z-Score")

                st.line_chart(
                    rolling_results["Z-Score"]
                )

                st.subheader("Trading Signals")

                st.dataframe(
                    backtest.tail(30),
                    use_container_width=True
                )

                st.subheader("Equity Curve")

                st.line_chart(
                    backtest["Equity"]
                )

                st.subheader("Trading Costs")

                st.metric(
                    "Total Trading Costs",
                    f"{backtest['Trading Cost'].sum():.4f}"
                )

        except Exception as error:
            st.error(f"Rolling pairs analysis failed: {error}")
