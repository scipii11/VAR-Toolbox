"""VAR module - Vector Autoregression model estimation and analysis."""

import numpy as np
from scipy import linalg
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
import matplotlib.pyplot as plt


@dataclass
class VARoption:
    """Options for VAR model estimation and analysis.
    
    Attributes
    ----------
    ident : str
        Identification scheme ('', 'short', 'long', 'iv', 'exog')
    nsteps : int
        Number of horizons for IRF/FEVD (default: 40)
    impact : float
        Shock size (0 = one std dev, 1 = unit shock)
    recurs : str
        MA representation ('wold' or 'comp')
    inference : int
        Bootstrap inference flag (not yet implemented)
    IV : ndarray, optional
        Instruments for IV identification
    exoshock : ndarray, optional
        Observed exogenous shock
    """
    ident: str = ''
    nsteps: int = 40
    impact: float = 0
    recurs: str = 'wold'
    inference: int = 0
    IV: Optional[np.ndarray] = None
    exoshock: Optional[np.ndarray] = None


def VARmodel(ENDO: np.ndarray, nlag: int, const: int = 1, 
             VARopt: Optional[VARoption] = None, 
             EXOG: Optional[np.ndarray] = None, 
             nlag_ex: int = 0) -> Dict[str, Any]:
    """
    Estimate a Vector Autoregression (VAR) model.
    
    Parameters
    ----------
    ENDO : ndarray
        Endogenous variables (nobs x nvar)
    nlag : int
        Lag length
    const : int, optional
        Constant specification (0=none, 1=constant, 2=constant+trend)
    VARopt : VARoption, optional
        Options structure
    EXOG : ndarray, optional
        Exogenous variables
    nlag_ex : int, optional
        Lag order for exogenous variables
    
    Returns
    -------
    results : dict
        Dictionary containing model estimates, IRF, FEVD, HD if identification specified
    """
    ENDO = np.asarray(ENDO, dtype=float)
    nobs, nvar = ENDO.shape
    
    if VARopt is None:
        VARopt = VARoption()
    
    # Build regressor matrix
    X_list = []
    
    # Add lags of endogenous variables
    max_lag = max(nlag, nlag_ex)
    for lag in range(1, nlag + 1):
        X_list.append(ENDO[lag:nobs, :])
    
    # Effective observations after removing lags
    eff_nobs = nobs - max_lag
    
    # Trim lagged matrices to common sample
    X_list_trimmed = []
    for X_lag in X_list:
        X_list_trimmed.append(X_lag[-eff_nobs:, :])
    
    # Add constant/trend
    if const == 1:
        X_list_trimmed.append(np.ones((eff_nobs, 1)))
    elif const == 2:
        X_list_trimmed.append(np.column_stack([np.ones(eff_nobs), np.arange(eff_nobs)]))
    
    # Add exogenous variables if provided
    if EXOG is not None:
        EXOG = np.asarray(EXOG)
        for lag in range(nlag_ex + 1):
            if lag == 0:
                X_list_trimmed.append(EXOG[max_lag:, :])
            else:
                X_list_trimmed.append(EXOG[max_lag-lag:-lag, :][-eff_nobs:, :])
    
    X = np.hstack(X_list_trimmed)
    
    # Build dependent variable matrix
    Y = ENDO[max_lag:nobs, :]
    
    # OLS estimation
    try:
        beta = np.linalg.lstsq(X, Y, rcond=None)[0]
    except Exception as e:
        raise RuntimeError(f"VAR estimation failed: {str(e)}")
    
    # Residuals and covariance
    Y_hat = X @ beta
    residuals = Y - Y_hat
    sigma = (residuals.T @ residuals) / (len(Y) - X.shape[1])
    
    # Store results
    results = {
        'beta': beta,
        'sigma': sigma,
        'residuals': residuals,
        'Y_hat': Y_hat,
        'nobs': len(Y),
        'nvar': nvar,
        'nlag': nlag,
        'const': const,
    }
    
    # Extract coefficient matrices for each lag
    F = np.zeros((nvar, nvar * nlag))
    for i in range(nlag):
        F[:, i*nvar:(i+1)*nvar] = beta[i*nvar:(i+1)*nvar, :].T
    
    results['F'] = F
    
    # If identification is specified, compute structural parameters
    if VARopt.ident:
        results = _compute_identification(results, VARopt, nlag)
    
    return results


def _compute_identification(results: Dict[str, Any], VARopt: VARoption, nlag: int) -> Dict[str, Any]:
    """Compute structural identification."""
    sigma = results['sigma']
    nvar = results['nvar']
    nsteps = VARopt.nsteps
    
    # Get reduced form MA representation
    F = results['F']
    Fp = F.reshape(nvar, nvar, nlag)
    
    # Compute B matrix based on identification scheme
    if VARopt.ident == 'short':
        # Short-run Cholesky identification
        B = np.linalg.cholesky(sigma).T
    elif VARopt.ident == 'long':
        # Long-run restrictions (Blanchard-Quah)
        # Long-run multiplier: (I - sum(A_i))^(-1)
        A_sum = np.sum(Fp, axis=2)
        LR_reduced = np.linalg.inv(np.eye(nvar) - A_sum)
        LR_cov = LR_reduced @ sigma @ LR_reduced.T
        
        # Cholesky of long-run covariance
        C = np.linalg.cholesky(LR_cov).T
        
        # B = (I - A)^(-1) ^ (-1) * C = (I - A) * C
        B = (np.eye(nvar) - A_sum) @ C
    else:
        # Default: Cholesky
        B = np.linalg.cholesky(sigma).T
    
    results['B'] = B
    results['Fp'] = Fp
    
    # Compute impulse responses
    IR = np.zeros((nsteps, nvar, nvar))
    IR[0, :, :] = B.T
    
    # Phi matrix for VAR(1) companion form
    if nlag > 1:
        Phi = np.zeros((nvar * nlag, nvar * nlag))
        Phi[:nvar, :] = F
        for i in range(1, nlag):
            Phi[i*nvar:(i+1)*nvar, (i-1)*nvar:i*nvar] = np.eye(nvar)
    else:
        Phi = F
    
    for t in range(1, nsteps):
        if nlag > 1:
            IR[t, :, :] = (Phi ** t)[:nvar, :nvar] @ B.T
        else:
            IR[t, :, :] = (F ** t) @ B.T
    
    results['IR'] = IR
    
    # Forecast error variance decomposition
    VD = np.zeros((nsteps, nvar, nvar))
    for t in range(nsteps):
        IR_cumsum = np.sum(IR[:t+1, :, :] ** 2, axis=0)
        total = np.sum(IR_cumsum, axis=1, keepdims=True)
        total[total == 0] = 1  # Avoid division by zero
        VD[t, :, :] = IR_cumsum / total * 100
    
    results['VD'] = VD
    
    return results


def VARprint(results: Dict[str, Any]) -> None:
    """Print VAR estimation results."""
    print("=" * 60)
    print("VAR Model Estimation Results")
    print("=" * 60)
    print(f"Number of observations: {results['nobs']}")
    print(f"Number of variables: {results['nvar']}")
    print(f"Lag order: {results['nlag']}")
    print(f"Constant: {results['const']}")
    print("\nCoefficient matrices:")
    if 'F' in results:
        print(results['F'])
    print("\nResidual covariance matrix:")
    print(results['sigma'])
    if 'B' in results:
        print("\nStructural impact matrix (B):")
        print(results['B'])
    if 'IR' in results:
        print(f"\nImpulse responses computed for {results['IR'].shape[0]} steps")
    print("=" * 60)


def VARirplot(results: Dict[str, Any], var_names: Optional[List[str]] = None) -> None:
    """Plot impulse response functions.
    
    Parameters
    ----------
    results : dict
        VAR model results containing 'IR' (impulse responses)
    var_names : list, optional
        Names of variables for axis labels
    """
    if 'IR' not in results:
        print("VARirplot: No impulse responses found. Run VARmodel with identification.")
        return
    
    IR = results['IR']  # shape: (nsteps, nvar, nvar)
    nsteps, nvar, _ = IR.shape
    
    if var_names is None:
        var_names = [f'Variable_{i+1}' for i in range(nvar)]
    
    fig, axes = plt.subplots(nvar, nvar, figsize=(5 * nvar, 4 * nvar))
    if nvar == 1:
        axes = np.array([[axes]])
    elif nvar == 2:
        if axes.ndim == 1:
            axes = axes.reshape(1, -1)
    
    steps_range = np.arange(nsteps)
    
    for i in range(nvar):  # Response variable (row)
        for j in range(nvar):  # Shock variable (column)
            ax = axes[i, j]
            ax.plot(steps_range, IR[:, i, j], linewidth=2)
            ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
            ax.set_title(f'Response of {var_names[i]}\nto shock in {var_names[j]}', fontsize=10)
            ax.set_xlabel('Periods')
            ax.set_ylabel('Response')
            ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def VARvdplot(results: Dict[str, Any], var_names: Optional[List[str]] = None) -> None:
    """Plot variance decomposition using stacked area charts.
    
    Parameters
    ----------
    results : dict
        VAR model results containing 'VD' (variance decomposition)
    var_names : list, optional
        Names of variables for legend and titles
    """
    if 'VD' not in results:
        print("VARvdplot: No variance decomposition found. Run VARmodel with identification.")
        return
    
    VD = results['VD']  # shape: (nsteps, nvar, nvar)
    nsteps, nvar, _ = VD.shape
    
    if var_names is None:
        var_names = [f'Variable_{i+1}' for i in range(nvar)]
    
    fig, axes = plt.subplots(1, nvar, figsize=(6 * nvar, 5))
    if nvar == 1:
        axes = [axes]
    
    steps_range = np.arange(1, nsteps + 1)
    
    for i in range(nvar):
        ax = axes[i]
        # VD[i, :, j] = contribution of shock j to variable i's forecast error variance
        contributions = VD[:, i, :]  # shape: (nsteps, nvar)
        
        ax.stackplot(steps_range, contributions.T, labels=var_names, alpha=0.8)
        ax.set_title(f'Forecast Error Variance Decomposition\nfor {var_names[i]}', fontsize=12)
        ax.set_xlabel('Forecast Horizon')
        ax.set_ylabel('Percentage of Variance')
        ax.set_xticks(steps_range[::max(1, nsteps//10)])  # Limit x-tick labels
        ax.set_ylim(0, 100)
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def VARhdplot(results: Dict[str, Any], var_names: Optional[List[str]] = None) -> None:
    """Plot historical decomposition (placeholder)."""
    print("VARhdplot: Plotting functionality not yet implemented.")


def OLSmodel(y: np.ndarray, x: np.ndarray, const: int = 1, 
             nlag_nw: Optional[int] = None) -> Dict[str, Any]:
    """
    Perform OLS regression with various standard error options.
    
    Parameters
    ----------
    y : ndarray
        Dependent variable
    x : ndarray
        Independent variables
    const : int
        Include constant (1=yes, 0=no)
    nlag_nw : int, optional
        Newey-West lag truncation
    
    Returns
    -------
    results : dict
        Regression results
    """
    y = np.asarray(y).flatten()
    x = np.asarray(x)
    
    if const:
        x = np.column_stack([x, np.ones(len(y))])
    
    nobs, nvar = x.shape
    
    # OLS estimation
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    yhat = x @ beta
    resid = y - yhat
    
    # Covariance matrix
    XtX_inv = np.linalg.inv(x.T @ x)
    sige = np.sum(resid**2) / (nobs - nvar)
    
    # Standard errors
    bstd = np.sqrt(np.diag(XtX_inv) * sige)
    tstat = beta / bstd
    
    # R-squared
    ss_res = np.sum(resid**2)
    ss_tot = np.sum((y - np.mean(y))**2)
    rsqr = 1 - ss_res / ss_tot
    rbar = 1 - (1 - rsqr) * (nobs - 1) / (nobs - nvar)
    
    # Durbin-Watson
    dw = np.sum(np.diff(resid)**2) / ss_res
    
    results = {
        'beta': beta,
        'bstd': bstd,
        'tstat': tstat,
        'rsqr': rsqr,
        'rbar': rbar,
        'dw': dw,
        'yhat': yhat,
        'resid': resid,
    }
    
    # Huber-White robust SEs
    u2 = resid**2
    XtXu2X = x.T @ np.diag(u2.flatten()) @ x
    vhw = XtX_inv @ XtXu2X @ XtX_inv
    results['bstd_HW'] = np.sqrt(np.diag(vhw))
    
    # Newey-West HAC SEs (simplified)
    if nlag_nw is not None and nlag_nw > 0:
        # Simplified NW estimator
        vnw = XtX_inv.copy()
        for lag in range(1, min(nlag_nw + 1, nobs - 1)):
            weight = 1 - lag / (nlag_nw + 1)
            for t in range(lag, nobs):
                vnw += weight * (x[t] * resid[t] * x[t-lag] * resid[t-lag]).reshape(-1, 1)
        vnw = XtX_inv @ vnw @ XtX_inv
        results['bstd_NW'] = np.sqrt(np.diag(vnw))
    
    return results


def OLSprint(results: Dict[str, Any]) -> None:
    """Print OLS results."""
    print("=" * 60)
    print("OLS Regression Results")
    print("=" * 60)
    print(f"Coefficients:")
    for i, (b, se, t) in enumerate(zip(results['beta'], results['bstd'], results['tstat'])):
        print(f"  Beta[{i}]: {b:.6f} (SE: {se:.6f}, t: {t:.3f})")
    print(f"\nR-squared: {results['rsqr']:.4f}")
    print(f"Adjusted R-squared: {results['rbar']:.4f}")
    print(f"Durbin-Watson: {results['dw']:.4f}")
    print("=" * 60)


@dataclass
class LPoption:
    """Options for Local Projections."""
    horizon: int = 1
    control: Optional[np.ndarray] = None


def LPmodel(Y: np.ndarray, X: np.ndarray, horizon: int = 1,
            LPopt: Optional[LPoption] = None) -> Dict[str, Any]:
    """Local Projections model (placeholder)."""
    print("LPmodel: Local Projections not yet implemented.")
    return {}


def LPirplot(results: Dict[str, Any]) -> None:
    """Plot LP impulse responses (placeholder)."""
    print("LPirplot: Not yet implemented.")


def ARDLmodel(y: np.ndarray, x: np.ndarray, p: int = 1, q: int = 1,
              const: int = 1) -> Dict[str, Any]:
    """ARDL model (placeholder)."""
    print("ARDLmodel: ARDL models not yet implemented.")
    return {}


def ARDLprint(results: Dict[str, Any]) -> None:
    """Print ARDL results (placeholder)."""
    print("ARDLprint: Not yet implemented.")


__all__ = [
    'VARoption', 'VARmodel', 'VARprint', 'VARirplot', 'VARvdplot', 'VARhdplot',
    'OLSmodel', 'OLSprint',
    'LPoption', 'LPmodel', 'LPirplot',
    'ARDLmodel', 'ARDLprint',
]
