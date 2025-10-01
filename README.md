# nvda-options-backlab

A comprehensive NVDA options backtesting toolkit with Monte Carlo simulations and Greeks analysis

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

## Features

- Historical NVDA options chain backtesting engine with customizable strategy templates (covered calls, iron condors, straddles)
- Monte Carlo simulation module for projecting strategy outcomes with configurable volatility assumptions and path distributions
- Real-time Greeks calculator (delta, gamma, theta, vega, rho) using Black-Scholes and binomial models via scipy/statsmodels
- Interactive Jupyter dashboards showing P&L distributions, Sharpe ratios, max drawdown, and win-rate statistics
- Volatility surface analysis and implied vs realized volatility comparison tools using pandas time series
