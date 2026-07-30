"""Utils module - Data utility functions."""

import numpy as np
from typing import Optional, List, Tuple


def vec(x: np.ndarray) -> np.ndarray:
    """
    Vectorize a matrix (column-wise stacking).
    
    Parameters
    ----------
    x : ndarray
        Input matrix
    
    Returns
    -------
    v : ndarray
        Column vector
    """
    return x.flatten(order='F')


def rows(x: np.ndarray) -> int:
    """Return number of rows."""
    return x.shape[0]


def cols(x: np.ndarray) -> int:
    """Return number of columns."""
    if x.ndim == 1:
        return 1
    return x.shape[1]


def NaN2Num(x: np.ndarray, value: float = 0.0) -> np.ndarray:
    """
    Replace NaN values with a specified number.
    
    Parameters
    ----------
    x : ndarray
        Input data
    value : float
        Replacement value (default: 0)
    
    Returns
    -------
    x_clean : ndarray
        Data with NaN replaced
    """
    x = np.asarray(x).copy()
    x[np.isnan(x)] = value
    return x


def Num2NaN(x: np.ndarray, value: float = 0.0) -> np.ndarray:
    """
    Replace specified values with NaN.
    
    Parameters
    ----------
    x : ndarray
        Input data
    value : float
        Value to replace with NaN (default: 0)
    
    Returns
    -------
    x_clean : ndarray
        Data with specified values replaced by NaN
    """
    x = np.asarray(x).copy()
    x[x == value] = np.nan
    return x


def CommonSample(*args: np.ndarray) -> Tuple[np.ndarray, ...]:
    """
    Return arrays with common sample (remove rows with any NaN).
    
    Parameters
    ----------
    *args : ndarray
        Variable number of input arrays (must have same number of rows)
    
    Returns
    -------
    *arrays : tuple of ndarray
        Arrays trimmed to common sample
    """
    if len(args) == 0:
        return ()
    
    # Stack all arrays horizontally to find common non-NaN rows
    args_list = [np.asarray(arg) for arg in args]
    
    # Ensure 2D
    args_2d = []
    for arr in args_list:
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        args_2d.append(arr)
    
    # Check row counts match
    nobs = args_2d[0].shape[0]
    for arr in args_2d:
        if arr.shape[0] != nobs:
            raise ValueError('All arrays must have the same number of rows')
    
    # Find rows without any NaN across all arrays
    combined = np.hstack(args_2d)
    mask = ~np.any(np.isnan(combined), axis=1)
    
    # Return trimmed arrays
    result = []
    for i, arr in enumerate(args_list):
        if arr.ndim == 1:
            result.append(arr[mask])
        else:
            result.append(arr[mask, :])
    
    return tuple(result)


def datatreat(data: np.ndarray, treat_missing: str = 'drop',
              fill_value: float = 0.0) -> np.ndarray:
    """
    Treat missing data in various ways.
    
    Parameters
    ----------
    data : ndarray
        Input data
    treat_missing : str
        Method: 'drop' (remove rows), 'fill' (fill with value), 
        'interpolate' (linear interpolation)
    fill_value : float
        Value to use for filling (if treat_missing='fill')
    
    Returns
    -------
    data_treated : ndarray
        Treated data
    """
    data = np.asarray(data).copy()
    
    if treat_missing == 'drop':
        mask = ~np.any(np.isnan(data), axis=1) if data.ndim > 1 else ~np.isnan(data)
        return data[mask]
    
    elif treat_missing == 'fill':
        data[np.isnan(data)] = fill_value
        return data
    
    elif treat_missing == 'interpolate':
        # Simple linear interpolation
        if data.ndim == 1:
            mask = np.isnan(data)
            if np.any(mask):
                x = np.arange(len(data))
                data[mask] = np.interp(x[mask], x[~mask], data[~mask])
        else:
            for col in range(data.shape[1]):
                mask = np.isnan(data[:, col])
                if np.any(mask):
                    x = np.arange(len(data))
                    data[mask, col] = np.interp(x[mask], x[~mask], data[~mask, col])
        return data
    
    else:
        raise ValueError(f"Unknown treat_missing method: {treat_missing}")


__all__ = ['vec', 'rows', 'cols', 'NaN2Num', 'Num2NaN', 'CommonSample', 'datatreat']
