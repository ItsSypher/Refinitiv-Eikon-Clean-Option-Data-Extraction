"""
Black-Scholes Greeks calculator for filling missing option data.

Computes IV (via Newton-Raphson) and Greeks (delta, gamma, vega, theta) 
when they are missing from the source data.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq


# Risk-free rate assumption (can be parameterized)
RISK_FREE_RATE = 0.05  # 5% annual


def d1(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """Calculate d1 in Black-Scholes formula."""
    if T <= 0 or sigma <= 0:
        return 0.0
    return (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))


def d2(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """Calculate d2 in Black-Scholes formula."""
    if T <= 0 or sigma <= 0:
        return 0.0
    return d1(S, K, T, r, sigma) - sigma * math.sqrt(T)


def bs_call_price(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """Black-Scholes call option price."""
    if T <= 0:
        return max(S - K, 0)
    if sigma <= 0:
        return max(S - K * math.exp(-r * T), 0)
    
    d1_val = d1(S, K, T, r, sigma)
    d2_val = d2(S, K, T, r, sigma)
    return S * norm.cdf(d1_val) - K * math.exp(-r * T) * norm.cdf(d2_val)


def bs_put_price(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """Black-Scholes put option price."""
    if T <= 0:
        return max(K - S, 0)
    if sigma <= 0:
        return max(K * math.exp(-r * T) - S, 0)
    
    d1_val = d1(S, K, T, r, sigma)
    d2_val = d2(S, K, T, r, sigma)
    return K * math.exp(-r * T) * norm.cdf(-d2_val) - S * norm.cdf(-d1_val)


def implied_volatility(
    option_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    is_call: bool,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> Optional[float]:
    """
    Calculate implied volatility using Brent's method.
    
    Returns IV as a decimal (e.g., 0.25 for 25% volatility).
    Returns None if IV cannot be computed.
    """
    if T <= 0 or option_price <= 0:
        return None
    
    # Intrinsic value check
    if is_call:
        intrinsic = max(S - K, 0)
    else:
        intrinsic = max(K - S, 0)
    
    # Option price should be at least intrinsic value
    if option_price < intrinsic * 0.99:  # Allow small tolerance
        return None
    
    # Define the objective function
    def objective(sigma):
        if is_call:
            return bs_call_price(S, K, T, r, sigma) - option_price
        else:
            return bs_put_price(S, K, T, r, sigma) - option_price
    
    try:
        # Search between 1% and 500% volatility
        iv = brentq(objective, 0.01, 5.0, xtol=tol, maxiter=max_iter)
        return iv
    except (ValueError, RuntimeError):
        # If Brent's method fails, try Newton-Raphson
        return _newton_iv(option_price, S, K, T, r, is_call, max_iter, tol)


def _newton_iv(
    option_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    is_call: bool,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> Optional[float]:
    """Newton-Raphson method for IV calculation."""
    sigma = 0.3  # Initial guess
    
    for _ in range(max_iter):
        if is_call:
            price = bs_call_price(S, K, T, r, sigma)
        else:
            price = bs_put_price(S, K, T, r, sigma)
        
        vega = bs_vega(S, K, T, r, sigma)
        
        if vega < 1e-10:
            return None
        
        diff = price - option_price
        if abs(diff) < tol:
            return sigma
        
        sigma = sigma - diff / vega
        
        # Keep sigma in reasonable bounds
        if sigma <= 0.001:
            sigma = 0.001
        if sigma > 5.0:
            sigma = 5.0
    
    return None


def bs_delta(S: float, K: float, T: float, r: float, sigma: float, is_call: bool) -> float:
    """Calculate delta."""
    if T <= 0:
        if is_call:
            return 1.0 if S > K else 0.0
        else:
            return -1.0 if S < K else 0.0
    if sigma <= 0:
        return 0.0
    
    d1_val = d1(S, K, T, r, sigma)
    if is_call:
        return norm.cdf(d1_val)
    else:
        return norm.cdf(d1_val) - 1


def bs_gamma(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """Calculate gamma (same for calls and puts)."""
    if T <= 0 or sigma <= 0 or S <= 0:
        return 0.0
    
    d1_val = d1(S, K, T, r, sigma)
    return norm.pdf(d1_val) / (S * sigma * math.sqrt(T))


def bs_vega(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """Calculate vega (same for calls and puts). Returns vega per 1% move in IV."""
    if T <= 0 or sigma <= 0:
        return 0.0
    
    d1_val = d1(S, K, T, r, sigma)
    # Vega per 1 point (100%) of IV, divide by 100 for per 1%
    return S * math.sqrt(T) * norm.pdf(d1_val) / 100


def bs_theta(S: float, K: float, T: float, r: float, sigma: float, is_call: bool) -> float:
    """Calculate theta (daily decay). Returns theta per day."""
    if T <= 0 or sigma <= 0:
        return 0.0
    
    d1_val = d1(S, K, T, r, sigma)
    d2_val = d2(S, K, T, r, sigma)
    
    # First term (same for calls and puts)
    term1 = -S * norm.pdf(d1_val) * sigma / (2 * math.sqrt(T))
    
    if is_call:
        term2 = -r * K * math.exp(-r * T) * norm.cdf(d2_val)
    else:
        term2 = r * K * math.exp(-r * T) * norm.cdf(-d2_val)
    
    # Return theta per day (divide annual theta by 365)
    return (term1 + term2) / 365


def compute_missing_greeks(
    S: float,
    K: float,
    T_years: float,
    option_price: Optional[float],
    is_call: bool,
    existing_iv: Optional[float] = None,
    existing_delta: Optional[float] = None,
    existing_gamma: Optional[float] = None,
    existing_vega: Optional[float] = None,
    existing_theta: Optional[float] = None,
    r: float = RISK_FREE_RATE,
) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float], Optional[float], bool]:
    """
    Compute missing Greeks and IV.
    
    Returns: (iv, delta, gamma, vega, theta, was_computed)
    - was_computed: True if any values were computed (vs. all were already present)
    """
    was_computed = False
    
    # Determine IV first (needed for other Greeks)
    iv = existing_iv
    if iv is None and option_price is not None and S is not None and S > 0:
        # IV from LSEG is in percentage (e.g., 25 for 25%), convert to decimal for calculation
        computed_iv = implied_volatility(option_price, S, K, T_years, r, is_call)
        if computed_iv is not None:
            iv = computed_iv * 100  # Convert back to percentage for output
            was_computed = True
    
    # Convert IV from percentage to decimal for Greek calculations
    sigma = iv / 100 if iv is not None else None
    
    # Compute missing Greeks if we have IV
    delta = existing_delta
    gamma = existing_gamma
    vega = existing_vega
    theta = existing_theta
    
    if sigma is not None and S is not None and S > 0 and T_years > 0:
        if delta is None:
            delta = bs_delta(S, K, T_years, r, sigma, is_call)
            was_computed = True
        
        if gamma is None:
            gamma = bs_gamma(S, K, T_years, r, sigma)
            was_computed = True
        
        if vega is None:
            vega = bs_vega(S, K, T_years, r, sigma)
            was_computed = True
        
        if theta is None:
            theta = bs_theta(S, K, T_years, r, sigma, is_call)
            was_computed = True
    
    return iv, delta, gamma, vega, theta, was_computed


def fill_missing_greeks_in_dataframe(df, inplace: bool = False):
    """
    Fill missing Greeks and IV in a DataFrame.
    
    Expects columns:
    - underlying_close, strike, dte
    - call_close, call_iv, call_delta, call_gamma, call_vega, call_theta
    - put_close, put_iv, put_delta, put_gamma, put_vega, put_theta
    
    Adds columns: call_iv_computed, put_iv_computed (bool flags)
    """
    import pandas as pd
    
    if not inplace:
        df = df.copy()
    
    # Track which values were computed
    df['call_computed'] = False
    df['put_computed'] = False
    
    for idx in df.index:
        row = df.loc[idx]
        
        S = row.get('underlying_close')
        K = row.get('strike')
        dte = row.get('dte')
        
        # Skip if missing essential data
        if pd.isna(S) or pd.isna(K) or pd.isna(dte) or dte <= 0:
            continue
        
        T_years = dte / 365.0
        
        # Process call
        call_price = row.get('call_close')
        if not pd.isna(call_price):
            call_iv, call_delta, call_gamma, call_vega, call_theta, computed = compute_missing_greeks(
                S=S, K=K, T_years=T_years,
                option_price=call_price,
                is_call=True,
                existing_iv=row.get('call_iv') if not pd.isna(row.get('call_iv')) else None,
                existing_delta=row.get('call_delta') if not pd.isna(row.get('call_delta')) else None,
                existing_gamma=row.get('call_gamma') if not pd.isna(row.get('call_gamma')) else None,
                existing_vega=row.get('call_vega') if not pd.isna(row.get('call_vega')) else None,
                existing_theta=row.get('call_theta') if not pd.isna(row.get('call_theta')) else None,
            )
            
            if computed:
                df.at[idx, 'call_computed'] = True
                if call_iv is not None:
                    df.at[idx, 'call_iv'] = call_iv
                if call_delta is not None:
                    df.at[idx, 'call_delta'] = call_delta
                if call_gamma is not None:
                    df.at[idx, 'call_gamma'] = call_gamma
                if call_vega is not None:
                    df.at[idx, 'call_vega'] = call_vega
                if call_theta is not None:
                    df.at[idx, 'call_theta'] = call_theta
        
        # Process put
        put_price = row.get('put_close')
        if not pd.isna(put_price):
            put_iv, put_delta, put_gamma, put_vega, put_theta, computed = compute_missing_greeks(
                S=S, K=K, T_years=T_years,
                option_price=put_price,
                is_call=False,
                existing_iv=row.get('put_iv') if not pd.isna(row.get('put_iv')) else None,
                existing_delta=row.get('put_delta') if not pd.isna(row.get('put_delta')) else None,
                existing_gamma=row.get('put_gamma') if not pd.isna(row.get('put_gamma')) else None,
                existing_vega=row.get('put_vega') if not pd.isna(row.get('put_vega')) else None,
                existing_theta=row.get('put_theta') if not pd.isna(row.get('put_theta')) else None,
            )
            
            if computed:
                df.at[idx, 'put_computed'] = True
                if put_iv is not None:
                    df.at[idx, 'put_iv'] = put_iv
                if put_delta is not None:
                    df.at[idx, 'put_delta'] = put_delta
                if put_gamma is not None:
                    df.at[idx, 'put_gamma'] = put_gamma
                if put_vega is not None:
                    df.at[idx, 'put_vega'] = put_vega
                if put_theta is not None:
                    df.at[idx, 'put_theta'] = put_theta
    
    return df


def recalculate_nan_percent(row) -> float:
    """Recalculate NaN percentage for a row after filling Greeks."""
    import pandas as pd
    
    data_cols = [
        'call_close', 'call_bid', 'call_ask', 'call_iv', 'call_delta', 
        'call_gamma', 'call_vega', 'call_theta', 'call_volume',
        'put_close', 'put_bid', 'put_ask', 'put_iv', 'put_delta', 
        'put_gamma', 'put_vega', 'put_theta', 'put_volume',
    ]
    total = len(data_cols)
    missing = sum(1 for c in data_cols if pd.isna(row.get(c)))
    return (missing / total) * 100 if total else 0.0
