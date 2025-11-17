"""Helper utilities for validation and common calculations."""

import numpy as np
from datetime import datetime, date
from typing import Union
import pandas as pd


def validate_positive(value: float, name: str) -> float:
    """
    Validate that a value is positive.
    
    Parameters
    ----------
    value : float
        Value to validate
    name : str
        Name of the parameter for error messages
        
    Returns
    -------
    float
        The validated value
        
    Raises
    ------
    ValueError
        If value is not positive
    """
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def validate_non_negative(value: float, name: str) -> float:
    """
    Validate that a value is non-negative.
    
    Parameters
    ----------
    value : float
        Value to validate
    name : str
        Name of the parameter for error messages
        
    Returns
    -------
    float
        The validated value
        
    Raises
    ------
    ValueError
        If value is negative
    """
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def validate_expiry(expiry: Union[datetime, date, str]) -> datetime:
    """
    Validate and convert expiry to datetime.
    
    Parameters
    ----------
    expiry : Union[datetime, date, str]
        Expiration date in various formats
        
    Returns
    -------
    datetime
        Validated expiry as datetime
        
    Raises
    ------
    ValueError
        If expiry format is invalid
    """
    if isinstance(expiry, datetime):
        return expiry
    elif isinstance(expiry, date):
        return datetime.combine(expiry, datetime.min.time())
    elif isinstance(expiry, str):
        # Try common date formats
        formats = ["%Y-%m-%d", "%m/%d/%Y", "%d-%m-%Y", "%Y%m%d"]
        for fmt in formats:
            try:
                return datetime.strptime(expiry, fmt)
            except ValueError:
                continue
        raise ValueError(f"Could not parse expiry date: {expiry}")
    else:
        raise ValueError(f"Invalid expiry type: {type(expiry)}")


def annualize_volatility(
    returns: Union[np.ndarray, pd.Series],
    periods_per_year: int = 252
) -> float:
    """
    Calculate annualized volatility from returns.
    
    Parameters
    ----------
    returns : Union[np.ndarray, pd.Series]
        Period returns (e.g., daily returns)
    periods_per_year : int
        Number of periods per year (252 for daily, 52 for weekly)
        
    Returns
    -------
    float
        Annualized volatility
    """
    if isinstance(returns, pd.Series):
        returns = returns.values
        
    returns = returns[~np.isnan(returns)]
    
    if len(returns) < 2:
        return 0.0
        
    return np.std(returns, ddof=1) * np.sqrt(periods_per_year)


def trading_days_to_expiry(
    current_date: Union[datetime, date],
    expiry_date: Union[datetime, date],
    holidays: list = None
) -> int:
    """
    Calculate trading days between two dates.
    
    Parameters
    ----------
    current_date : Union[datetime, date]
        Start date
    expiry_date : Union[datetime, date]
        End date
    holidays : list, optional
        List of holiday dates to exclude
        
    Returns
    -------
    int
        Number of trading days
    """
    if isinstance(current_date, datetime):
        current_date = current_date.date()
    if isinstance(expiry_date, datetime):
        expiry_date = expiry_date.date()
        
    if holidays is None:
        holidays = []
        
    # Convert holidays to date objects
    holidays = [
        h.date() if isinstance(h, datetime) else h
        for h in holidays
    ]
    
    # Use pandas business day calculation
    bdays = pd.bdate_range(start=current_date, end=expiry_date, freq='B')
    
    # Exclude holidays
    trading_days = [d.date() for d in bdays if d.date() not in holidays]
    
    return len(trading_days)


def time_to_expiry_years(
    current_date: Union[datetime, date],
    expiry_date: Union[datetime, date],
    trading_days_per_year: int = 252
) -> float:
    """
    Calculate time to expiry in years based on trading days.
    
    Parameters
    ----------
    current_date : Union[datetime, date]
        Start date
    expiry_date : Union[datetime, date]
        End date  
    trading_days_per_year : int
        Number of trading days per year
        
    Returns
    -------
    float
        Time to expiry in years
    """
    days = trading_days_to_expiry(current_date, expiry_date)
    return max(0, days / trading_days_per_year)


def calculate_log_returns(prices: Union[np.ndarray, pd.Series]) -> np.ndarray:
    """
    Calculate log returns from price series.
    
    Parameters
    ----------
    prices : Union[np.ndarray, pd.Series]
        Price series
        
    Returns
    -------
    np.ndarray
        Log returns
    """
    if isinstance(prices, pd.Series):
        prices = prices.values
        
    prices = prices[~np.isnan(prices)]
    
    if len(prices) < 2:
        return np.array([])
        
    return np.diff(np.log(prices))


def calculate_simple_returns(prices: Union[np.ndarray, pd.Series]) -> np.ndarray:
    """
    Calculate simple returns from price series.
    
    Parameters
    ----------
    prices : Union[np.ndarray, pd.Series]
        Price series
        
    Returns
    -------
    np.ndarray
        Simple returns
    """
    if isinstance(prices, pd.Series):
        prices = prices.values
        
    prices = prices[~np.isnan(prices)]
    
    if len(prices) < 2:
        return np.array([])
        
    return np.diff(prices) / prices[:-1]
