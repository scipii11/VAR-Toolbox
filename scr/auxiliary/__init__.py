"""
Auxiliary functions for VAR Toolbox.

Contains statistical utility functions ported from MATLAB.
"""

import numpy as np
from scipy import stats
from scipy.special import betainc, beta


def tdis_prb(x, n):
    """
    Calculate t-probabilities for elements in x-vector.
    
    Parameters
    ----------
    x : array_like
        Vector containing computed t-values
    n : int
        Degrees of freedom parameter
    
    Returns
    -------
    y : ndarray
        Vector of marginal probability levels
    
    See Also
    --------
    tdis_inv : Inverse t-distribution CDF
    
    Notes
    -----
    Ported from MATLAB VAR Toolbox by James P. LeSage
    """
    x = np.asarray(x)
    if n <= 0:
        raise ValueError('dof is negative or zero in tdis_prb')
    
    x2 = n / (n + x**2)
    one = x2 >= 1
    if np.any(one):
        x2[one] = 1 - 1e-12
    zip_mask = x2 <= 0
    if np.any(zip_mask):
        x2[zip_mask] = 1e-12
    
    tmp = 1.0 - 0.5 * betainc(0.5 * n, 0.5, x2)
    y = 2 * (1 - tmp)
    return y


def tdis_inv(p, a):
    """
    Returns the inverse (quantile) at x of the t(n) distribution.
    
    Parameters
    ----------
    p : array_like
        Vector of probabilities
    a : int
        Scalar dof parameter
    
    Returns
    -------
    x : ndarray
        Vector of tinv at each element of p of the t(a) distribution
    
    See Also
    --------
    tdis_prb : t-distribution probability
    beta_inv : Inverse beta CDF
    
    Notes
    -----
    Ported from MATLAB VAR Toolbox by Anders Holtsberg
    """
    p = np.asarray(p)
    s = p < 0.5
    p = p + (1 - 2*p) * s
    p = 1 - (2 * (1 - p))
    x = beta_inv(p, 1/2, a/2)
    x = x * a / ((1 - x))
    x = (1 - 2*s) * np.sqrt(x)
    return x


def beta_pdf(x, a, b):
    """
    Probability density function of the Beta distribution.
    
    Parameters
    ----------
    x : array_like
        Values at which to evaluate the PDF
    a : float
        Beta distribution parameter (a > 0)
    b : float
        Beta distribution parameter (b > 0)
    
    Returns
    -------
    pdf : ndarray
        PDF values at x
    
    Notes
    -----
    Mean = a/(a+b), Variance = ab/((a+b)^2*(a+b+1))
    """
    x = np.asarray(x)
    # Handle boundary cases
    result = np.zeros_like(x, dtype=float)
    mask = (x > 0) & (x < 1)
    if np.any(mask):
        result[mask] = (np.power(x[mask], a - 1) * 
                       np.power(1 - x[mask], b - 1) / 
                       beta(a, b))
    return result


def beta_inv(p, a, b):
    """
    Inverse of the CDF (quantile) of the Beta(a,b) distribution.
    
    Parameters
    ----------
    p : array_like
        Vector of probabilities
    a : float
        Beta distribution parameter (a > 0)
    b : float
        Beta distribution parameter (b > 0)
    
    Returns
    -------
    x : ndarray
        Quantiles at each element of p for the Beta(a,b) distribution
    
    See Also
    --------
    beta_pdf : Beta PDF
    betainc : Incomplete beta function
    
    Notes
    -----
    Ported from MATLAB VAR Toolbox by Anders Holtsberg
    Uses Newton-Raphson iteration for inversion.
    """
    p = np.asarray(p)
    if np.any((a <= 0) | (b <= 0)):
        raise ValueError('beta_inv parameter a or b is nonpositive')
    if np.any(np.abs(2*p - 1) > 1):
        raise ValueError('beta_inv: A probability should be 0<=p<=1')
    
    x = a / (a + b)
    dx = 1
    max_iter = 1000
    iter_count = 0
    
    while np.any(np.abs(dx) > 256 * np.finfo(float).eps * np.maximum(x, 1)):
        if iter_count > max_iter:
            break
        pdf_vals = beta_pdf(x, a, b)
        # Avoid division by zero
        pdf_vals = np.where(pdf_vals == 0, np.finfo(float).eps, pdf_vals)
        dx = (betainc(x, a, b) - p) / pdf_vals
        x = x - dx
        x = x + (dx - x) / 2 * (x < 0)
        iter_count += 1
    
    return x


def trimr(x, n1, n2):
    """
    Trim rows from beginning and end of matrix/vector.
    
    Parameters
    ----------
    x : array_like
        Input matrix or vector
    n1 : int
        Number of rows to trim from beginning
    n2 : int
        Number of rows to trim from end
    
    Returns
    -------
    trimmed : ndarray
        Trimmed array
    """
    x = np.asarray(x)
    if n1 == 0 and n2 == 0:
        return x.copy()
    if n2 == 0:
        return x[n1:, :].copy() if x.ndim > 1 else x[n1:].copy()
    if n1 == 0:
        return x[:-n2, :].copy() if x.ndim > 1 else x[:-n2].copy()
    return x[n1:-n2, :].copy() if x.ndim > 1 else x[n1:-n2].copy()


def lag(x, n=1):
    """
    Create lagged values of a vector/matrix.
    
    Parameters
    ----------
    x : array_like
        Input data (nobs x nvar)
    n : int, optional
        Number of lags (default: 1)
    
    Returns
    -------
    lagged : ndarray
        Lagged values with NaN padding at the beginning
    """
    x = np.asarray(x)
    nobs = x.shape[0]
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    nvar = x.shape[1]
    
    lagged = np.full((nobs + n, nvar), np.nan)
    lagged[n:nobs+n, :] = x
    return lagged


def adf(y, lags=None, trend='c'):
    """
    Augmented Dickey-Fuller unit root test.
    
    Parameters
    ----------
    y : array_like
        Time series data
    lags : int, optional
        Number of lagged differences to include
    trend : str, optional
        'c' for constant only, 'ct' for constant and trend, 'nc' for no constant
    
    Returns
    -------
    results : dict
        Dictionary containing test statistic, critical values, and p-value
    """
    y = np.asarray(y).flatten()
    nobs = len(y)
    
    if lags is None:
        lags = int(np.floor(4 * (nobs / 100)**(2/9)))
    
    # Prepare differenced series
    dy = np.diff(y)
    
    # Build regressor matrix based on trend specification
    if trend == 'c':
        X = np.column_stack([y[:-1], np.ones(len(dy))])
    elif trend == 'ct':
        X = np.column_stack([y[:-1], np.ones(len(dy)), np.arange(1, len(dy)+1)])
    elif trend == 'nc':
        X = y[:-1].reshape(-1, 1)
    else:
        raise ValueError("trend must be 'c', 'ct', or 'nc'")
    
    # Add lagged differences
    for i in range(1, lags + 1):
        if i < len(dy):
            X = np.column_stack([X, dy[:-i]])
    
    # Adjust y for lags
    min_len = min(X.shape[0], len(dy))
    y_reg = dy[-min_len:]
    X_reg = X[-min_len:, :]
    
    # OLS estimation
    try:
        beta = np.linalg.lstsq(X_reg, y_reg, rcond=None)[0]
        residuals = y_reg - X_reg @ beta
        
        # Compute standard error of beta[0] (ADF coefficient)
        n = len(y_reg)
        k = X_reg.shape[1]
        sige = np.sum(residuals**2) / (n - k)
        XtX_inv = np.linalg.inv(X_reg.T @ X_reg)
        se_beta0 = np.sqrt(sige * XtX_inv[0, 0])
        
        # ADF test statistic
        adf_stat = beta[0] / se_beta0
        
        # Approximate p-value using response surface (simplified)
        # For more accurate values, use statsmodels
        if trend == 'c':
            crit_vals = {'1%': -3.43, '5%': -2.86, '10%': -2.57}
        elif trend == 'ct':
            crit_vals = {'1%': -3.96, '5%': -3.41, '10%': -3.12}
        else:
            crit_vals = {'1%': -2.58, '5%': -1.95, '10%': -1.62}
        
        # Simple p-value approximation
        if adf_stat < crit_vals['1%']:
            pval = 0.01
        elif adf_stat < crit_vals['5%']:
            pval = 0.05
        elif adf_stat < crit_vals['10%']:
            pval = 0.10
        else:
            pval = 0.50
        
        return {
            'stat': adf_stat,
            'pvalue': pval,
            'crit_vals': crit_vals,
            'lags': lags,
            'nobs': n,
            'trend': trend
        }
    except Exception as e:
        raise RuntimeError(f"ADF test failed: {str(e)}")


def ols(y, x):
    """
    Ordinary least squares regression.
    
    Parameters
    ----------
    y : array_like
        Dependent variable vector (nobs x 1)
    x : array_like
        Independent variables matrix (nobs x nvar)
    
    Returns
    -------
    results : dict
        Dictionary containing regression results:
        - beta: coefficient estimates
        - tstat: t-statistics
        - bstd: standard errors
        - yhat: fitted values
        - resid: residuals
        - sige: residual variance
        - rsqr: R-squared
        - rbar: adjusted R-squared
        - dw: Durbin-Watson statistic
        - bint: 95% confidence intervals
    
    Notes
    -----
    Ported from MATLAB VAR Toolbox by James P. LeSage
    """
    y = np.asarray(y).flatten()
    x = np.asarray(x)
    
    nobs, nvar = x.shape
    if len(y) != nobs:
        raise ValueError('x and y must have same # obs in ols')
    
    results = {}
    results['meth'] = 'ols'
    results['y'] = y
    results['nobs'] = nobs
    results['nvar'] = nvar
    
    # Use QR decomposition for numerical stability
    Q, R = np.linalg.qr(x, mode='reduced')
    xpxi = np.linalg.inv(R.T @ R)
    
    results['beta'] = xpxi @ (x.T @ y)
    results['yhat'] = x @ results['beta']
    results['resid'] = y - results['yhat']
    
    sigu = results['resid'].T @ results['resid']
    results['sige'] = sigu / (nobs - nvar)
    
    tmp = results['sige'] * np.diag(xpxi)
    sigb = np.sqrt(tmp)
    results['bstd'] = sigb
    
    tcrit = -tdis_inv(0.025, nobs - nvar)
    results['bint'] = np.column_stack([
        results['beta'] - tcrit * sigb,
        results['beta'] + tcrit * sigb
    ])
    
    results['tstat'] = results['beta'] / sigb
    
    ym = y - np.mean(y)
    rsqr1 = sigu
    rsqr2 = ym.T @ ym
    results['rsqr'] = 1.0 - rsqr1 / rsqr2
    
    rsqr1 = rsqr1 / (nobs - nvar)
    rsqr2 = rsqr2 / (nobs - 1.0)
    if rsqr2 != 0:
        results['rbar'] = 1 - (rsqr1 / rsqr2)
    else:
        results['rbar'] = results['rsqr']
    
    ediff = results['resid'][1:] - results['resid'][:-1]
    results['dw'] = (ediff.T @ ediff) / sigu
    
    return results
