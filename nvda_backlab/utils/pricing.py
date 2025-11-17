"""Common option pricing utilities using Black-Scholes model.

This module provides reusable pricing functions used across
the Greeks calculator and backtesting engine.
"""

import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
from typing import Tuple, Optional


def calculate_d1_d2(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float
) -> Tuple[float, float]:
    """
    Calculate d1 and d2 parameters for Black-Scholes model.
    
    Parameters
    ----------
    S : float
        Current underlying price
    K : float
        Strike price
    T : float
        Time to expiration in years
    r : float
        Risk-free interest rate (annualized)
    sigma : float
        Volatility (annualized)
        
    Returns
    -------
    Tuple[float, float]
        d1 and d2 values
        
    Raises
    ------
    ValueError
        If T <= 0 or sigma <= 0
    """
    if T <= 0:
        raise ValueError("Time to expiration must be positive")
    if sigma <= 0:
        raise ValueError("Volatility must be positive")
        
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    
    return d1, d2


def black_scholes_call(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float
) -> float:
    """
    Calculate Black-Scholes call option price.
    
    Parameters
    ----------
    S : float
        Current underlying price
    K : float
        Strike price
    T : float
        Time to expiration in years
    r : float
        Risk-free interest rate (annualized)
    sigma : float
        Volatility (annualized)
        
    Returns
    -------
    float
        Call option price
    """
    if T <= 0:
        return max(0, S - K)
        
    d1, d2 = calculate_d1_d2(S, K, T, r, sigma)
    call_price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    
    return call_price


def black_scholes_put(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float
) -> float:
    """
    Calculate Black-Scholes put option price.
    
    Parameters
    ----------
    S : float
        Current underlying price
    K : float
        Strike price
    T : float
        Time to expiration in years
    r : float
        Risk-free interest rate (annualized)
    sigma : float
        Volatility (annualized)
        
    Returns
    -------
    float
        Put option price
    """
    if T <= 0:
        return max(0, K - S)
        
    d1, d2 = calculate_d1_d2(S, K, T, r, sigma)
    put_price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    
    return put_price


def black_scholes_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = "call"
) -> float:
    """
    Calculate Black-Scholes option price.
    
    Parameters
    ----------
    S : float
        Current underlying price
    K : float
        Strike price
    T : float
        Time to expiration in years
    r : float
        Risk-free interest rate (annualized)
    sigma : float
        Volatility (annualized)
    option_type : str
        Either 'call' or 'put'
        
    Returns
    -------
    float
        Option price
        
    Raises
    ------
    ValueError
        If option_type is not 'call' or 'put'
    """
    option_type = option_type.lower()
    
    if option_type == "call":
        return black_scholes_call(S, K, T, r, sigma)
    elif option_type == "put":
        return black_scholes_put(S, K, T, r, sigma)
    else:
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'")


def implied_volatility(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: str = "call",
    precision: float = 1e-6,
    max_iterations: int = 100
) -> Optional[float]:
    """
    Calculate implied volatility using Brent's method.
    
    Parameters
    ----------
    market_price : float
        Observed market price of the option
    S : float
        Current underlying price
    K : float
        Strike price
    T : float
        Time to expiration in years
    r : float
        Risk-free interest rate (annualized)
    option_type : str
        Either 'call' or 'put'
    precision : float
        Desired precision for the IV
    max_iterations : int
        Maximum number of iterations
        
    Returns
    -------
    Optional[float]
        Implied volatility, or None if it cannot be calculated
    """
    if T <= 0:
        return None
        
    # Check for intrinsic value violations
    if option_type.lower() == "call":
        intrinsic = max(0, S - K * np.exp(-r * T))
    else:
        intrinsic = max(0, K * np.exp(-r * T) - S)
        
    if market_price < intrinsic:
        return None
        
    def objective(sigma):
        return black_scholes_price(S, K, T, r, sigma, option_type) - market_price
    
    try:
        # Search between 0.01% and 500% volatility
        iv = brentq(objective, 0.0001, 5.0, xtol=precision, maxiter=max_iterations)
        return iv
    except (ValueError, RuntimeError):
        return None


def vega_bs(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float
) -> float:
    """
    Calculate Black-Scholes vega (same for calls and puts).
    
    This is useful for Newton-Raphson IV calculation.
    
    Parameters
    ----------
    S : float
        Current underlying price
    K : float
        Strike price
    T : float
        Time to expiration in years
    r : float
        Risk-free interest rate (annualized)
    sigma : float
        Volatility (annualized)
        
    Returns
    -------
    float
        Vega (sensitivity to 1% change in volatility)
    """
    if T <= 0:
        return 0.0
        
    d1, _ = calculate_d1_d2(S, K, T, r, sigma)
    vega = S * norm.pdf(d1) * np.sqrt(T) / 100  # Per 1% change
    
    return vega
