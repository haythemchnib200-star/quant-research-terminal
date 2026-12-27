
# Quant Research Terminal

A Python-based quantitative research platform for market analysis, portfolio optimization, strategy backtesting, risk measurement, and statistical research.

## Overview

Quant Research Terminal is an educational quantitative finance research application built with Python and Streamlit.

It combines multiple quantitative research tools in one interactive dashboard.

## Features

### Market Data
- Historical market data retrieval
- Market data validation
- Data cleaning and caching
- Return calculations

### Portfolio Research
- Portfolio performance analysis
- Portfolio optimization
- Efficient frontier simulation
- Correlation analysis
- Performance attribution

### Risk Management
- Portfolio risk metrics
- Monte Carlo simulation
- Historical stress testing
- Risk decomposition
- Rolling volatility analysis

### Strategy Research
- Moving average strategies
- Strategy backtesting
- Commission and slippage modeling
- Parameter sensitivity analysis
- Walk-forward validation
- Adaptive optimization
- Benchmark comparison

### Statistical Research
- Factor analysis
- Pairs trading
- Rolling cointegration research
- Rolling hedge ratio estimation
- Z-score trading signals

### Data Persistence
- SQLite database
- Research run storage
- Research history retrieval
- Reusable configurations

## Technology Stack

- Python
- Streamlit
- Pandas
- NumPy
- SciPy
- Statsmodels
- Plotly
- yfinance
- SQLite
- Pytest

## Project Structure

```text
QuantResearchTerminal/
│
├── app.py
├── requirements.txt
│
├── data/
│   ├── market_data.py
│   └── data_validation.py
│
├── research/
│   ├── indicators.py
│   ├── portfolio.py
│   ├── optimization.py
│   ├── efficient_frontier.py
│   ├── risk.py
│   ├── attribution.py
│   ├── stress_testing.py
│   ├── risk_decomposition.py
│   ├── factor_analysis.py
│   ├── pairs_trading.py
│   └── rolling_pairs.py
│
├── backtesting/
│   ├── engine.py
│   ├── metrics.py
│   ├── validation.py
│   ├── robustness.py
│   ├── walk_forward.py
│   ├── optimizer.py
│   ├── adaptive_walk_forward.py
│   ├── benchmark.py
│   ├── rolling_analysis.py
│   ├── monte_carlo.py
│   └── execution.py
│
├── database/
│   └── storage.py
│
└── tests/
    ├── test_research.py
    ├── test_execution.py
    ├── test_data_validation.py
    ├── test_rolling_pairs.py
    ├── test_integration.py
    └── test_storage.py
```

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd QuantResearchTerminal
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Application

```bash
python -m streamlit run app.py
```

## Running Tests

```bash
pytest -v
```

## Database

The application uses SQLite for research result persistence.

The database is initialized automatically when the storage functions are called.

## Research Limitations

This project is an educational research platform, not a production trading system.

Important limitations include:

- Historical data quality depends on external data providers.
- Backtests may not fully represent real execution conditions.
- Transaction costs and market impact are simplified.
- Some factor models use educational synthetic factors.
- Rolling statistical relationships may change over time.
- No live order execution is implemented.

## Future Development

Potential improvements include:

- Limit order book simulation
- High-frequency market-making simulation
- Advanced execution algorithms
- More sophisticated statistical arbitrage
- Machine-learning-based alpha research

## Author

mohamed haythem chnib