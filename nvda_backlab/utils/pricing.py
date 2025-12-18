"""Options pricing models and calculations.

This module provides implementations of various options pricing models
including Black-Scholes and binomial tree methods for calculating
theoretical option prices and Greeks.
"""

from typing import Literal, NamedTuple, Optional, Union
import numpy as np
from scipy import stats


class OptionPrice(NamedTuple):
    """Container for option pricing results.
    
    Attributes:
        price: Theoretical option price.
        delta: Rate of change of option price with respect to underlying.
        gamma: Rate of change of delta with respect to underlying.
        theta: Rate of change of option price with respect to time.
        vega: Rate of change of option price with respect to volatility.
        rho: Rate of change of option price with respect to interest rate.
    """
    price: float
    delta: float
    gamma: float
    theta: float
    vega: float
    rho: float


def black_scholes(
    spot: float,
    strike: float,
    time_to_expiry: float,
    volatility: float,
    risk_free_rate: float,
    option_type: Literal["call", "put"] = "call",
    dividend_yield: float = 0.0,
) -> OptionPrice:
    """Calculate option price and Greeks using Black-Scholes model.
    
    Implements the Black-Scholes-Merton formula for European options
    with continuous dividend yield adjustment.
    
    Args:
        spot: Current price of the underlying asset.
        strike: Strike price of the option.
        time_to_expiry: Time to expiration in years.
        volatility: Annualized volatility (as decimal, e.g., 0.20 for 20%).
        risk_free_rate: Risk-free interest rate (as decimal).
        option_type: Either 'call' or 'put'.
        dividend_yield: Continuous dividend yield (as decimal).
        
    Returns:
        OptionPrice containing theoretical price and all Greeks.
        
    Raises:
        ValueError: If option_type is not 'call' or 'put'.
        ValueError: If time_to_expiry is non-positive.
        
    Example:
        >>> result = black_scholes(100, 100, 0.25, 0.20, 0.05, 'call')
        >>> print(f"Price: ${result.price:.2f}, Delta: {result.delta:.4f}")
    """
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'")
    
    if time_to_expiry <= 0:
        raise ValueError(f"time_to_expiry must be positive, got {time_to_expiry}")
    
    sqrt_t = np.sqrt(time_to_expiry)
    
    d1 = (
        np.log(spot / strike)
        + (risk_free_rate - dividend_yield + 0.5 * volatility ** 2) * time_to_expiry
    ) / (volatility * sqrt_t)
    
    d2 = d1 - volatility * sqrt_t
    
    # Standard normal CDF and PDF
    n_d1 = stats.norm.cdf(d1)
    n_d2 = stats.norm.cdf(d2)
    n_neg_d1 = stats.norm.cdf(-d1)
    n_neg_d2 = stats.norm.cdf(-d2)
    pdf_d1 = stats.norm.pdf(d1)
    
    # Discount factors
    exp_div = np.exp(-dividend_yield * time_to_expiry)
    exp_rf = np.exp(-risk_free_rate * time_to_expiry)
    
    if option_type == "call":
        price = spot * exp_div * n_d1 - strike * exp_rf * n_d2
        delta = exp_div * n_d1
        rho = strike * time_to_expiry * exp_rf * n_d2 / 100
    else:
        price = strike * exp_rf * n_neg_d2 - spot * exp_div * n_neg_d1
        delta = -exp_div * n_neg_d1
        rho = -strike * time_to_expiry * exp_rf * n_neg_d2 / 100
    
    # Greeks (same for both call and put)
    gamma = exp_div * pdf_d1 / (spot * volatility * sqrt_t)
    vega = spot * exp_div * pdf_d1 * sqrt_t / 100
    theta = (
        -spot * exp_div * pdf_d1 * volatility / (2 * sqrt_t)
        - risk_free_rate * strike * exp_rf * (n_d2 if option_type == "call" else n_neg_d2)
        + dividend_yield * spot * exp_div * (n_d1 if option_type == "call" else n_neg_d1)
    ) / 365
    
    return OptionPrice(
        price=float(price),
        delta=float(delta),
        gamma=float(gamma),
        theta=float(theta),
        vega=float(vega),
        rho=float(rho),
    )


def binomial_tree(
    spot: float,
    strike: float,
    time_to_expiry: float,
    volatility: float,
    risk_free_rate: float,
    option_type: Literal["call", "put"] = "call",
    steps: int = 100,
    american: bool = False,
) -> float:
    """Calculate option price using Cox-Ross-Rubinstein binomial tree.
    
    Implements the CRR binomial model which can price both European
    and American style options.
    
    Args:
        spot: Current price of the underlying asset.
        strike: Strike price of the option.
        time_to_expiry: Time to expiration in years.
        volatility: Annualized volatility (as decimal).
        risk_free_rate: Risk-free interest rate (as decimal).
        option_type: Either 'call' or 'put'.
        steps: Number of time steps in the tree (higher = more accurate).
        american: If True, calculate American option price with early exercise.
        
    Returns:
        Theoretical option price.
        
    Raises:
        ValueError: If option_type is not 'call' or 'put'.
        ValueError: If steps is less than 1.
        
    Note:
        For European options, Black-Scholes is generally preferred.
        This method is primarily useful for American options.
    """
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'")
    
    if steps < 1:
        raise ValueError(f"steps must be at least 1, got {steps}")
    
    dt = time_to_expiry / steps
    u = np.exp(volatility * np.sqrt(dt))
    d = 1 / u
    p = (np.exp(risk_free_rate * dt) - d) / (u - d)
    discount = np.exp(-risk_free_rate * dt)
    
    # Build price tree at expiration
    prices = spot * (u ** np.arange(steps, -1, -1)) * (d ** np.arange(0, steps + 1))
    
    # Calculate option values at expiration
    if option_type == "call":
        values = np.maximum(prices - strike, 0)
    else:
        values = np.maximum(strike - prices, 0)
    
    # Work backwards through tree
    for i in range(steps - 1, -1, -1):
        prices = spot * (u ** np.arange(i, -1, -1)) * (d ** np.arange(0, i + 1))
        values = discount * (p * values[:-1] + (1 - p) * values[1:])
        
        if american:
            if option_type == "call":
                exercise_values = np.maximum(prices - strike, 0)
            else:
                exercise_values = np.maximum(strike - prices, 0)
            values = np.maximum(values, exercise_values)
    
    return float(values[0])


def implied_volatility(
    market_price: float,
    spot: float,
    strike: float,
    time_to_expiry: float,
    risk_free_rate: float,
    option_type: Literal["call", "put"] = "call",
    tolerance: float = 1e-6,
    max_iterations: int = 100,
) -> Optional[float]:
    """Calculate implied volatility using Newton-Raphson method.
    
    Finds the volatility that makes the Black-Scholes theoretical price
    equal to the observed market price.
    
    Args:
        market_price: Observed market price of the option.
        spot: Current price of the underlying asset.
        strike: Strike price of the option.
        time_to_expiry: Time to expiration in years.
        risk_free_rate: Risk-free interest rate (as decimal).
        option_type: Either 'call' or 'put'.
        tolerance: Convergence tolerance for the solver.
        max_iterations: Maximum number of Newton-Raphson iterations.
        
    Returns:
        Implied volatility as a decimal, or None if solver doesn't converge.
        
    Example:
        >>> iv = implied_volatility(5.50, 100, 100, 0.25, 0.05, 'call')
        >>> if iv is not None:
        ...     print(f"Implied Vol: {iv:.1%}")
    """
    vol = 0.20  # Initial guess
    
    for _ in range(max_iterations):
        result = black_scholes(
            spot, strike, time_to_expiry, vol, risk_free_rate, option_type
        )
        price_diff = result.price - market_price
        
        if abs(price_diff) < tolerance:
            return vol
        
        if result.vega < 1e-10:
            return None
        
        # Newton-Raphson update (vega is per 1% move, so multiply by 100)
        vol -= price_diff / (result.vega * 100)
        
        if vol <= 0:
            vol = 0.01
        elif vol > 5:
            vol = 5.0
    
    return None
