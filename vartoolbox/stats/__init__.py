"""Stats module - Statistical utility functions."""

import numpy as np
from typing import Optional


def MovAvg(x: np.ndarray, window: int = 5, center: bool = False) -> np.ndarray:
    """
    Compute moving average.
    
    Parameters
    ----------
    x : ndarray
        Input data (nobs x nvar)
    window : int
        Window size for moving average
    center : bool
        If True, center the window
    
    Returns
    -------
    ma : ndarray
        Moving average
    """
    x = np.asarray(x)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    
    nobs, nvar = x.shape
    ma = np.full_like(x, np.nan, dtype=float)
    
    half_win = window // 2
    for i in range(nobs):
        if center:
            start = max(0, i - half_win)
            end = min(nobs, i + half_win + 1)
        else:
            start = max(0, i - window + 1)
            end = i + 1
        
        if end > start:
            ma[i, :] = np.nanmean(x[start:end, :], axis=0)
    
    return ma if nvar > 1 else ma.flatten()


def MovStd(x: np.ndarray, window: int = 5, center: bool = False) -> np.ndarray:
    """
    Compute moving standard deviation.
    
    Parameters
    ----------
    x : ndarray
        Input data (nobs x nvar)
    window : int
        Window size
    center : bool
        If True, center the window
    
    Returns
    -------
    mstd : ndarray
        Moving standard deviation
    """
    x = np.asarray(x)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    
    nobs, nvar = x.shape
    mstd = np.full_like(x, np.nan, dtype=float)
    
    half_win = window // 2
    for i in range(nobs):
        if center:
            start = max(0, i - half_win)
            end = min(nobs, i + half_win + 1)
        else:
            start = max(0, i - window + 1)
            end = i + 1
        
        if end - start > 1:
            mstd[i, :] = np.nanstd(x[start:end, :], axis=0, ddof=1)
    
    return mstd if nvar > 1 else mstd.flatten()


def SummStats(x: np.ndarray) -> dict:
    """
    Compute summary statistics.
    
    Parameters
    ----------
    x : ndarray
        Input data (nobs x nvar)
    
    Returns
    -------
    stats : dict
        Dictionary with mean, std, min, max, median, skewness, kurtosis
    """
    from scipy import stats as sp_stats
    
    x = np.asarray(x)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    
    nobs, nvar = x.shape
    result = {
        'nobs': nobs,
        'nvar': nvar,
        'mean': np.nanmean(x, axis=0),
        'std': np.nanstd(x, axis=0, ddof=1),
        'min': np.nanmin(x, axis=0),
        'max': np.nanmax(x, axis=0),
        'median': np.nanmedian(x, axis=0),
        'skewness': sp_stats.skew(x, axis=0, nan_policy='omit'),
        'kurtosis': sp_stats.kurtosis(x, axis=0, nan_policy='omit')
    }
    return result


def CorrTable(x: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Compute correlation table.
    
    Parameters
    ----------
    x : ndarray
        Input data (nobs x nvar_x)
    y : ndarray, optional
        Second input data (nobs x nvar_y)
    
    Returns
    -------
    corr : ndarray
        Correlation matrix
    """
    x = np.asarray(x)
    if y is not None:
        y = np.asarray(y)
        if x.shape[0] != y.shape[0]:
            raise ValueError('x and y must have same number of observations')
        combined = np.column_stack([x, y])
    else:
        combined = x
    
    # Remove rows with NaN
    mask = ~np.any(np.isnan(combined), axis=1)
    combined_clean = combined[mask, :]
    
    if combined_clean.shape[0] < 2:
        raise ValueError('Insufficient non-NaN observations')
    
    corr = np.corrcoef(combined_clean, rowvar=False)
    return corr


def CrossCorrelation(x: np.ndarray, y: np.ndarray, maxlag: int = 10) -> np.ndarray:
    """
    Compute cross-correlation between two series.
    
    Parameters
    ----------
    x : ndarray
        First time series
    y : ndarray
        Second time series
    maxlag : int
        Maximum lag to compute
    
    Returns
    -------
    xcorr : ndarray
        Cross-correlation values from -maxlag to +maxlag
    """
    x = np.asarray(x).flatten()
    y = np.asarray(y).flatten()
    
    if len(x) != len(y):
        raise ValueError('x and y must have same length')
    
    # Remove NaN
    mask = ~(np.isnan(x) | np.isnan(y))
    x = x[mask]
    y = y[mask]
    
    # Standardize
    x = (x - np.mean(x)) / np.std(x)
    y = (y - np.mean(y)) / np.std(y)
    
    n = len(x)
    xcorr = np.zeros(2 * maxlag + 1)
    
    for lag in range(-maxlag, maxlag + 1):
        if lag < 0:
            xcorr[maxlag + lag] = np.sum(x[:lag] * y[-lag:]) / n
        elif lag > 0:
            xcorr[maxlag + lag] = np.sum(x[lag:] * y[:-lag]) / n
        else:
            xcorr[maxlag] = np.sum(x * y) / n
    
    return xcorr


def censor(x: np.ndarray, lower: Optional[float] = None, 
           upper: Optional[float] = None) -> np.ndarray:
    """
    Censor values outside specified bounds.
    
    Parameters
    ----------
    x : ndarray
        Input data
    lower : float, optional
        Lower bound
    upper : float, optional
        Upper bound
    
    Returns
    -------
    x_censored : ndarray
        Censored data
    """
    x = np.asarray(x).copy()
    if lower is not None:
        x[x < lower] = lower
    if upper is not None:
        x[x > upper] = upper
    return x


__all__ = ['MovAvg', 'MovStd', 'SummStats', 'CorrTable', 'CrossCorrelation', 'censor']
