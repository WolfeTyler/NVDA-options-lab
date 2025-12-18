"""Utility helper functions for the NVDA options backtesting toolkit.

This module provides common utility functions used across the backtesting
engine, including date handling, data validation, and formatting helpers.
"""

from datetime import date, datetime, timedelta
from typing import List, Optional, Sequence, Tuple, Union
import numpy as np
import pandas as pd


DateLike = Union[str, date, datetime, pd.Timestamp]


def parse_date(date_input: DateLike) -> date:
    """Parse various date formats into a date object.
    
    Handles multiple input formats including strings, datetime objects,
    and pandas Timestamps.
    
    Args:
        date_input: Date in various formats:
            - String: 'YYYY-MM-DD', 'MM/DD/YYYY', 'YYYY/MM/DD'
            - datetime.date or datetime.datetime
            - pandas.Timestamp
            
    Returns:
        A datetime.date object.
        
    Raises:
        ValueError: If the date format is not recognized.
        
    Example:
        >>> parse_date('2024-01-15')
        datetime.date(2024, 1, 15)
        >>> parse_date(datetime(2024, 1, 15, 10, 30))
        datetime.date(2024, 1, 15)
    """
    if isinstance(date_input, date) and not isinstance(date_input, datetime):
        return date_input
    
    if isinstance(date_input, datetime):
        return date_input.date()
    
    if isinstance(date_input, pd.Timestamp):
        return date_input.date()
    
    if isinstance(date_input, str):
        # Try common formats
        formats = ["%Y-%m-%d", "%m/%d/%Y", "%Y/%m/%d", "%d-%m-%Y"]
        for fmt in formats:
            try:
                return datetime.strptime(date_input, fmt).date()
            except ValueError:
                continue
        raise ValueError(f"Could not parse date string: '{date_input}'")
    
    raise ValueError(f"Unsupported date type: {type(date_input).__name__}")


def trading_days_between(
    start_date: DateLike,
    end_date: DateLike,
    holidays: Optional[Sequence[DateLike]] = None,
) -> int:
    """Calculate number of trading days between two dates.
    
    Excludes weekends and optionally provided holidays.
    
    Args:
        start_date: Start date (inclusive).
        end_date: End date (inclusive).
        holidays: Optional sequence of holiday dates to exclude.
        
    Returns:
        Number of trading days between the dates.
        
    Example:
        >>> trading_days_between('2024-01-01', '2024-01-05')
        4  # Mon-Thu (Fri would be 5th day)
    """
    start = parse_date(start_date)
    end = parse_date(end_date)
    
    if start > end:
        start, end = end, start
    
    holiday_set = set()
    if holidays:
        holiday_set = {parse_date(h) for h in holidays}
    
    count = 0
    current = start
    while current <= end:
        if current.weekday() < 5 and current not in holiday_set:
            count += 1
        current += timedelta(days=1)
    
    return count


def annualize_returns(
    returns: Union[float, np.ndarray, pd.Series],
    periods_per_year: int = 252,
) -> Union[float, np.ndarray, pd.Series]:
    """Annualize periodic returns.
    
    Converts returns from their native frequency to annual equivalent
    using compound growth formula.
    
    Args:
        returns: Periodic return(s) as decimal (e.g., 0.01 for 1%).
        periods_per_year: Number of periods in a year (252 for daily).
        
    Returns:
        Annualized return(s) in same format as input.
        
    Example:
        >>> annualize_returns(0.001, 252)  # 0.1% daily
        0.286...  # ~28.6% annually
    """
    return (1 + returns) ** periods_per_year - 1


def calculate_sharpe_ratio(
    returns: Union[np.ndarray, pd.Series],
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """Calculate annualized Sharpe ratio.
    
    Measures risk-adjusted return as excess return per unit of volatility.
    
    Args:
        returns: Array of periodic returns.
        risk_free_rate: Annualized risk-free rate (default 0).
        periods_per_year: Number of periods per year for annualization.
        
    Returns:
        Annualized Sharpe ratio.
        
    Note:
        Returns NaN if volatility is zero or near-zero.
    """
    if len(returns) < 2:
        return np.nan
    
    excess_returns = returns - risk_free_rate / periods_per_year
    mean_excess = np.mean(excess_returns)
    std_excess = np.std(excess_returns, ddof=1)
    
    if std_excess < 1e-10:
        return np.nan
    
    return float(mean_excess / std_excess * np.sqrt(periods_per_year))


def calculate_max_drawdown(
    equity_curve: Union[np.ndarray, pd.Series],
) -> Tuple[float, int, int]:
    """Calculate maximum drawdown from an equity curve.
    
    Args:
        equity_curve: Array or Series of portfolio values over time.
        
    Returns:
        Tuple of (max_drawdown, peak_index, trough_index) where:
            - max_drawdown: Maximum percentage decline from peak (as positive decimal)
            - peak_index: Index of the peak before max drawdown
            - trough_index: Index of the trough during max drawdown
            
    Example:
        >>> equity = [100, 110, 105, 115, 100, 120]
        >>> dd, peak, trough = calculate_max_drawdown(equity)
        >>> print(f"Max DD: {dd:.1%}")  # From 115 to 100 = 13.0%
    """
    equity = np.asarray(equity_curve)
    
    if len(equity) < 2:
        return 0.0, 0, 0
    
    # Calculate running maximum
    running_max = np.maximum.accumulate(equity)
    
    # Calculate drawdowns
    drawdowns = (running_max - equity) / running_max
    
    # Find maximum drawdown
    trough_idx = int(np.argmax(drawdowns))
    peak_idx = int(np.argmax(equity[:trough_idx + 1])) if trough_idx > 0 else 0
    max_dd = float(drawdowns[trough_idx])
    
    return max_dd, peak_idx, trough_idx


def format_currency(value: float, decimals: int = 2) -> str:
    """Format a number as USD currency string.
    
    Args:
        value: Numeric value to format.
        decimals: Number of decimal places.
        
    Returns:
        Formatted currency string.
        
    Example:
        >>> format_currency(1234.5)
        '$1,234.50'
        >>> format_currency(-500)
        '-$500.00'
    """
    if value < 0:
        return f"-${abs(value):,.{decimals}f}"
    return f"${value:,.{decimals}f}"


def format_percentage(value: float, decimals: int = 2) -> str:
    """Format a decimal as percentage string.
    
    Args:
        value: Decimal value (e.g., 0.15 for 15%).
        decimals: Number of decimal places in output.
        
    Returns:
        Formatted percentage string.
        
    Example:
        >>> format_percentage(0.156)
        '15.60%'
    """
    return f"{value * 100:.{decimals}f}%"
