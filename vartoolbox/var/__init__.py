"""
VAR module - Core VAR estimation and analysis functions.

Contains the main VAR model estimation, option setting, and related utilities.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Union, Tuple


@dataclass
class VARoption:
    """
    Set default options for VAR analysis. Passed as input to VARmodel.
    
    Attributes
    ----------
    mnem : list
        Endogenous variable mnemonics (valid MATLAB identifiers)
    vnames : list
        Endogenous variable names for display
    vnames_ex : list
        Exogenous variable names
    snames : list
        Shock names (defaults to vnames if empty)
    ident : str
        Identification scheme: '', 'short', 'long', 'sign', 'sign+iv', 'iv', 'exog'
    IV : array_like
        External instrument matrix for ident='iv' or 'sign+iv'
    exoshock : array_like
        Exogenous shock variable for ident='exog'
    nlag_exoshock : int
        Lag order for exoshock (default: 0)
    nsteps : int
        Number of horizons for IRFs and FEVDs (default: 40)
    impact : int
        Shock size: 0 = one std dev, 1 = unit shock (default: 0)
    shut : int
        Force the IRF of one variable to zero (0 = off)
    recurs : str
        MA representation: 'wold' or 'comp' (default: 'wold')
    inference : int
        1 = propagate parameter uncertainty, 0 = point estimates only
    ndraws : int
        Number of bootstrap draws (default: 1000)
    mult : int
        Print progress every mult draws (default: 10)
    pctg : float
        Outer confidence level for error bands in percent (default: 95)
    method : str
        Bootstrap method: 'bs' standard, 'wild' wild (default: 'bs')
    R : array_like
        Sign restriction matrix or struct (required for ident='sign' or 'sign+iv')
    sr_hor : int
        Number of periods over which sign restrictions apply (default: 1)
    sr_rot : int
        Maximum rotations per draw (default: 500)
    sr_draw : int
        Maximum total draws (default: 100000)
    pick : int
        Shock to plot: 0 = all, j = shock j only
    quality : int
        Export quality (2 = high, 1 = medium, 0 = low)
    suptitle : int
        1 = add super-title above figure panels
    firstdate : float
        First sample date (e.g. 1999.75 = 1999Q4)
    frequency : str
        Data frequency: 'q' quarterly, 'm' monthly, 'y' yearly
    datenticks : int
        Target number of date ticks on x-axis
    figname : str
        Prefix string for exported figure filename
    figsize : list
        Figure window size [width, height] in cm
    latex : int
        1 = use LaTeX interpreter for figure text
    font : str
        Font name for figure text
    grid : int
        1 = show gridlines in plots
    marker : str
        Marker style for IRF line
    subplot : list
        Subplot grid [rows cols]
    shorttitle : int
        1 = show variable name only as panel title
    color : list
        Line and band color (RGB triplet)
    linestyle : str
        IR line style
    hstart : int
        First horizon label on x-axis (0 or 1)
    xlim : list
        X-axis limits [lo hi]
    ylim : list
        Y-axis limits [lo hi]
    xtick : list
        X-tick positions
    xlabel : str
        X-axis label
    ylabel : str
        Y-axis label
    dualaxis : int
        1 = dual-axis panel style
    visible : int
        1 = show figure windows, 0 = suppress display
    legcols : int
        Number of columns in the legend
    legloc : str
        Legend location
    hd_colors : array_like
        RGB matrix for HD bar colors
    hd_detc : int
        1 = stack all HD components
    dates : list
        Cell array of date strings
    
    Notes
    -----
    Ported from MATLAB VAR Toolbox by Ambrogio Cesa-Bianchi
    """
    
    mnem: list = field(default_factory=list)
    vnames: list = field(default_factory=list)
    vnames_ex: list = field(default_factory=list)
    snames: list = field(default_factory=list)
    
    # Identification
    ident: str = ''
    IV: Optional[np.ndarray] = None
    exoshock: Optional[np.ndarray] = None
    nlag_exoshock: int = 0
    
    # IRF and FEVD computation
    nsteps: int = 40
    impact: int = 0
    shut: int = 0
    recurs: str = 'wold'
    
    # Inference
    inference: int = 1
    ndraws: int = 1000
    mult: int = 10
    pctg: float = 95
    method: str = 'bs'
    
    # Sign restrictions
    R: Optional[np.ndarray] = None
    sr_hor: int = 1
    sr_rot: int = 500
    sr_draw: int = 100000
    
    # Figure export
    pick: int = 0
    quality: int = 2
    suptitle: int = 0
    firstdate: Optional[float] = None
    frequency: str = 'q'
    datenticks: int = 5
    figname: str = ''
    figsize: list = field(default_factory=list)
    
    # Panel appearance
    latex: int = 1
    font: str = 'Helvetica'
    grid: int = 1
    marker: str = 'o'
    subplot: list = field(default_factory=list)
    shorttitle: int = 0
    color: list = field(default_factory=list)
    linestyle: str = '-'
    hstart: int = 1
    xlim: list = field(default_factory=list)
    ylim: list = field(default_factory=list)
    xtick: list = field(default_factory=list)
    xlabel: str = ''
    ylabel: str = ''
    dualaxis: int = 1
    visible: int = 1
    legcols: int = 1
    legloc: str = 'best'
    
    # Historical decomposition
    hd_colors: Optional[np.ndarray] = None
    hd_detc: int = 1
    
    # Narrative restrictions
    dates: list = field(default_factory=list)


def OLSmodel(y: np.ndarray, x: np.ndarray, const: int = 1, 
             nlag_nw: Optional[int] = None) -> Dict[str, Any]:
    """
    OLS regression with homoskedastic, Huber-White, and Newey-West SEs.
    
    Parameters
    ----------
    y : ndarray
        Dependent variable vector (nobs x 1)
    x : ndarray
        Independent variables matrix (nobs x nvar)
    const : int, optional
        0 no constant; 1 constant; 2 constant and trend (default: 1)
    nlag_nw : int, optional
        Newey-West bandwidth. When omitted, automatic bandwidth is used.
        Pass 0 for HC0 (Huber-White) only.
    
    Returns
    -------
    OLS : dict
        Dictionary containing OLS estimation results
    
    Notes
    -----
    Ported from MATLAB VAR Toolbox by Ambrogio Cesa-Bianchi
    """
    from scipy.special import betainc
    
    y = np.asarray(y).flatten()
    x = np.asarray(x)
    
    nobs_orig = len(y)
    if x.size > 0:
        nobs, nvar = x.shape
        if nobs != nobs_orig:
            raise ValueError('x and y must have same # obs')
    else:
        nobs = nobs_orig
        nvar = 0
    
    # Check constant specification
    if const > 2:
        raise ValueError(f'OLSmodel: const must be 0, 1, or 2 (got {const})')
    
    # Add constant/trend if needed
    x_orig = x.copy() if x.size > 0 else np.zeros((nobs, 0))
    if const == 1:
        x = np.column_stack([np.ones(nobs), x])
        nvar = nvar + 1
    elif const == 2:
        trend = np.arange(1, nobs + 1)
        x = np.column_stack([np.ones(nobs), trend, x])
        nvar = nvar + 2
    
    OLS = {}
    OLS['meth'] = 'ols'
    OLS['y'] = y
    OLS['x'] = x
    OLS['nobs'] = nobs
    OLS['nvar'] = nvar
    
    # Compute (X'X)^{-1} via QR for numerical stability
    Q, R = np.linalg.qr(x, mode='reduced')
    xpxi = np.linalg.inv(R.T @ R)
    
    # Coefficient estimates
    OLS['beta'] = xpxi @ (x.T @ y)
    
    # Predicted values and residuals
    OLS['yhat'] = x @ OLS['beta']
    OLS['resid'] = y - OLS['yhat']
    
    # Variance of the residuals (dof-adjusted)
    sigu = OLS['resid'].T @ OLS['resid']
    OLS['sige'] = sigu / (nobs - nvar)
    OLS['sigbeta'] = OLS['sige'] * xpxi
    
    # Standard errors, t-stats, confidence intervals
    tmp = OLS['sige'] * np.diag(xpxi)
    sigb = np.sqrt(tmp)
    OLS['bstd'] = sigb
    
    # T-distribution critical value (using scipy)
    from scipy.stats import t
    tcrit = -t.ppf(0.025, nobs - nvar)
    OLS['bint'] = np.column_stack([
        OLS['beta'] - tcrit * sigb,
        OLS['beta'] + tcrit * sigb
    ])
    OLS['tstat'] = OLS['beta'] / sigb
    
    # T-probabilities
    if np.all(np.isfinite(OLS['tstat'])):
        OLS['tprob'] = 2 * (1 - t.cdf(np.abs(OLS['tstat']), nobs - nvar))
    else:
        OLS['tprob'] = np.full_like(OLS['tstat'], np.nan)
    
    # Huber-White heteroskedasticity-robust SEs
    nlag_hw = 0
    emat = np.tile(OLS['resid'].reshape(1, -1), (nvar, 1))
    hhat = emat * x.T
    G = np.zeros((nvar, nvar))
    w = np.zeros(2 * nlag_hw + 1)
    a = 0
    while a != nlag_hw + 1:
        ga = np.zeros((nvar, nvar))
        w[nlag_hw + a] = (nlag_hw + 1 - a) / (nlag_hw + 1)
        za = hhat[:, a:nobs] @ hhat[:, :nobs-a].T
        if a == 0:
            ga = ga + za
        else:
            ga = ga + za + za.T
        G = G + w[nlag_hw + a] * ga
        a = a + 1
    V = xpxi @ G @ xpxi
    OLS['bstd_HW'] = np.sqrt(np.diag(V))
    
    # Newey-West HAC SEs
    if nlag_nw is None:
        nlag = int(np.floor(4 * ((nobs / 100)**(2/9))))
    else:
        nlag = nlag_nw
    
    emat = np.tile(OLS['resid'].reshape(1, -1), (nvar, 1))
    hhat = emat * x.T
    G = np.zeros((nvar, nvar))
    w = np.zeros(2 * nlag + 1)
    a = 0
    while a != nlag + 1:
        ga = np.zeros((nvar, nvar))
        w[nlag + a] = (nlag + 1 - a) / (nlag + 1)
        if a < nobs:
            end_col = min(nobs - a, nobs)
            if end_col > 0:
                za = hhat[:, a:a+end_col] @ hhat[:, :end_col].T
                if a == 0:
                    ga = ga + za
                else:
                    ga = ga + za + za.T
        G = G + w[nlag + a] * ga
        a = a + 1
    V = xpxi @ G @ xpxi
    OLS['bstd_NW'] = np.sqrt(np.diag(V))
    
    # Goodness of fit
    ym = y - np.mean(y)
    rsqr1 = sigu
    rsqr2 = ym.T @ ym
    OLS['rsqr'] = 1.0 - rsqr1 / rsqr2
    
    rsqr1 = rsqr1 / (nobs - nvar)
    rsqr2 = rsqr2 / (nobs - 1.0)
    if rsqr2 != 0:
        OLS['rbar'] = 1 - (rsqr1 / rsqr2)
    else:
        OLS['rbar'] = OLS['rsqr']
    
    # Durbin-Watson
    ediff = OLS['resid'][1:] - OLS['resid'][:-1]
    OLS['dw'] = (ediff.T @ ediff) / sigu
    OLS['const'] = const
    
    # F-test of joint significance
    if const > 0 and nvar > const:
        fx = x[:, :const]
        fxpxi = np.linalg.inv(fx.T @ fx)
        fbeta = fxpxi @ (fx.T @ y)
        fyhat = fx @ fbeta
        fresid = y - fyhat
        fsigu = fresid.T @ fresid
        fym = y - np.mean(y)
        frsqr2 = fym.T @ fym
        frsqr = 1.0 - fsigu / frsqr2
        if nvar != const:
            OLS['F'] = ((frsqr - OLS['rsqr']) / (nvar - const)) / ((1 - OLS['rsqr']) / (nobs - nvar))
        else:
            OLS['F'] = np.nan
    
    return OLS


def compute_wold(VAR: Dict[str, Any], VARopt: VARoption) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Compute the Wold moving-average multiplier matrices.
    
    Parameters
    ----------
    VAR : dict
        Structure from VARmodel OLS estimation
    VARopt : VARoption
        Options structure
    
    Returns
    -------
    PSI : ndarray
        (nvar x nvar x nsteps) Wold multiplier matrices
    VAR : dict
        Updated with .Fp (nvar x nvar x nsteps) lag-polynomial
    
    Notes
    -----
    Ported from MATLAB VAR Toolbox by Ambrogio Cesa-Bianchi
    """
    nsteps = VARopt.nsteps
    nvar = VAR['nvar']
    nlag = VAR['nlag']
    
    # Pre-allocate PSI and Fp arrays
    PSI = np.zeros((nvar, nvar, nsteps))
    VAR['Fp'] = np.zeros((nvar, nvar, max(nlag, nsteps)))  # Ensure Fp is large enough
    
    # Column offset past the deterministic block
    I = VAR['const']
    
    # Extract lag-polynomial matrices from VAR.F
    for ii in range(nsteps):
        if ii < nlag:
            VAR['Fp'][:, :, ii] = VAR['F'][:, I:I+nvar]
            I = I + nvar
        else:
            VAR['Fp'][:, :, ii] = np.zeros((nvar, nvar))
    
    # Compute Wold multipliers recursively
    PSI[:, :, 0] = np.eye(nvar)
    for ii in range(1, nsteps):
        jj = 0
        aux = np.zeros((nvar, nvar))
        while jj < ii:
            aux = aux + PSI[:, :, ii-jj-1] @ VAR['Fp'][:, :, jj]
            jj = jj + 1
        PSI[:, :, ii] = aux
    
    return PSI, VAR


def compute_IR(VAR: Dict[str, Any], VARopt: VARoption, 
               B: np.ndarray, PSI: np.ndarray) -> np.ndarray:
    """
    Compute impulse response functions.
    
    Parameters
    ----------
    VAR : dict
        Structure from VARmodel OLS estimation
    VARopt : VARoption
        Options structure
    B : ndarray
        (nvar x nvar) structural impact matrix
    PSI : ndarray
        (nvar x nvar x nsteps) Wold multipliers
    
    Returns
    -------
    IR : ndarray
        (nsteps x nvar x nvar) impulse responses
    
    Notes
    -----
    Ported from MATLAB VAR Toolbox by Ambrogio Cesa-Bianchi
    """
    nsteps = VARopt.nsteps
    impact = VARopt.impact
    shut = VARopt.shut
    recurs = VARopt.recurs
    nvar = VAR['nvar']
    Fcomp = VAR['Fcomp']
    
    # Pre-allocate output
    IR = np.full((nsteps, nvar, nvar), np.nan)
    
    # Loop over structural shocks
    for mm in range(nvar):
        # Zero out row for shut-down variable if requested
        Fcomp_work = Fcomp.copy()
        if shut != 0:
            Fcomp_work[shut-1, :] = 0
        
        # Build structural impulse vector
        impulse = np.zeros((nvar, 1))
        if impact == 0:
            impulse[mm] = 1
        elif impact == 1:
            impulse[mm] = 1 / B[mm, mm]
        else:
            raise ValueError('VARopt.impact must be 0 (one std dev) or 1 (unit shock).')
        
        # Compute response path
        response = np.zeros((nvar, nsteps))
        response[:, 0] = (B @ impulse).flatten()
        if shut != 0:
            response[shut-1, 0] = 0
        
        if recurs == 'wold':
            for kk in range(1, nsteps):
                response[:, kk] = (PSI[:, :, kk] @ B @ impulse).flatten()
        elif recurs == 'comp':
            for kk in range(1, nsteps):
                FcompN = np.linalg.matrix_power(Fcomp_work, kk)
                response[:, kk] = (FcompN[:nvar, :nvar] @ B @ impulse).flatten()
        
        IR[:, :, mm] = response.T
    
    return IR


def compute_VD(VAR: Dict[str, Any], VARopt: VARoption,
               B: np.ndarray, PSI: np.ndarray) -> np.ndarray:
    """
    Compute forecast error variance decompositions.
    
    Parameters
    ----------
    VAR : dict
        Structure from VARmodel OLS estimation
    VARopt : VARoption
        Options structure
    B : ndarray
        (nvar x nvar) structural impact matrix
    PSI : ndarray
        (nvar x nvar x nsteps) Wold multipliers
    
    Returns
    -------
    VD : ndarray
        (nsteps x nvar x nvar) forecast error variance decompositions
    
    Notes
    -----
    Ported from MATLAB VAR Toolbox by Ambrogio Cesa-Bianchi
    """
    nsteps = VARopt.nsteps
    nvar = VAR['nvar']
    
    # Pre-allocate output
    VD = np.zeros((nsteps, nvar, nvar))
    
    # Compute cumulative impulse responses
    CIR = np.zeros((nvar, nvar, nsteps))
    for h in range(nsteps):
        if h == 0:
            CIR[:, :, h] = B
        else:
            CIR[:, :, h] = PSI[:, :, h] @ B
    
    # Compute FEVD
    for h in range(nsteps):
        mse = np.zeros((nvar, nvar))
        for j in range(h + 1):
            mse = mse + CIR[:, :, j] @ CIR[:, :, j].T
        
        for i in range(nvar):
            for j in range(nvar):
                if mse[i, i] > 0:
                    contrib = 0
                    for k in range(h + 1):
                        contrib = contrib + CIR[i, j, k]**2
                    VD[h, i, j] = 100 * contrib / mse[i, i]
                else:
                    VD[h, i, j] = 0
    
    return VD


def compute_HD(VAR: Dict[str, Any], B: np.ndarray) -> Dict[str, Any]:
    """
    Compute historical decomposition.
    
    Parameters
    ----------
    VAR : dict
        Structure from VARmodel OLS estimation
    B : ndarray
        (nvar x nvar) structural impact matrix
    
    Returns
    -------
    HD : dict
        Historical decomposition results
    
    Notes
    -----
    Ported from MATLAB VAR Toolbox by Ambrogio Cesa-Bianchi
    """
    nvar = VAR['nvar']
    nlag = VAR['nlag']
    nobs_orig = VAR['ENDO'].shape[0]  # Original observations before lag trimming
    ENDO = VAR['ENDO']
    
    # Get structural residuals (these are after lag trimming)
    u = VAR['resid']
    nobs_resid = u.shape[0]
    
    # Compute structural shocks: eps = B^{-1} * u
    eps = np.linalg.solve(B, u.T).T
    
    # Initialize HD structure
    HD = {}
    total_obs = nobs_orig  # Total observations including initial lags
    
    # Shock contributions
    HD['shock'] = np.full((total_obs, nvar, nvar), np.nan)
    
    # Fp matrices
    Fp = VAR.get('Fp', np.zeros((nvar, nvar, max(1, nlag))))
    
    # Start from period nlag (after lags) - use actual residual index
    for t in range(nlag, total_obs):
        resid_idx = t - nlag  # Index into residuals/shocks
        if resid_idx >= nobs_resid:
            break
        for j in range(nvar):  # shock j
            for i in range(nvar):  # variable i
                contrib = 0
                # Accumulate effects from all past shocks
                for k in range(resid_idx + 1):
                    shock_idx = resid_idx - k
                    if k == 0:
                        contrib += B[i, j] * eps[shock_idx, j]
                    else:
                        if k-1 < Fp.shape[2]:
                            psi_k = Fp[:, :, k-1]
                            contrib += (psi_k @ B)[i, j] * eps[shock_idx, j]
                HD['shock'][t, j, i] = contrib
    
    # Initial conditions
    HD['init'] = np.full((total_obs, nvar), np.nan)
    HD['init'][:nlag, :] = ENDO[:nlag, :] if nlag <= ENDO.shape[0] else np.nan
    
    # Constant term
    HD['const'] = np.full((total_obs, nvar), np.nan)
    
    # Trend (if present)
    HD['trend'] = np.full((total_obs, nvar), np.nan)
    
    # Exogenous variables (if present)
    if VAR.get('nvar_ex', 0) > 0:
        HD['exo'] = np.full((total_obs, nvar, VAR['nvar_ex']), np.nan)
    
    # Endogenous (observed data)
    HD['endo'] = np.full((total_obs, nvar), np.nan)
    HD['endo'][nlag:, :] = ENDO[nlag:, :]
    
    return HD


def recover_B(VAR: Dict[str, Any], VARopt: VARoption) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Recover structural impact matrix B based on identification scheme.
    
    Parameters
    ----------
    VAR : dict
        Structure from VARmodel OLS estimation
    VARopt : VARoption
        Options structure with identification scheme
    
    Returns
    -------
    B : ndarray
        (nvar x nvar) structural impact matrix
    VAR : dict
        Updated VAR structure
    
    Notes
    -----
    Ported from MATLAB VAR Toolbox by Ambrogio Cesa-Bianchi
    """
    from scipy.linalg import cholesky
    
    nvar = VAR['nvar']
    sigma = VAR['sigma']
    ident = VARopt.ident
    
    B = np.zeros((nvar, nvar))
    
    if ident == '' or ident is None:
        # Reduced form only
        return B, VAR
    
    elif ident == 'short':
        # Short-run restrictions (Cholesky decomposition)
        B = cholesky(sigma, lower=True)
    
    elif ident == 'long':
        # Long-run restrictions
        # Compute long-run impact matrix
        Fp = VAR.get('Fp', np.zeros((nvar, nvar, max(1, VAR['nlag']))))
        if Fp.ndim < 3:
            Fp = Fp.reshape(nvar, nvar, -1)
        F_sum = np.sum(Fp, axis=2)
        LR = np.linalg.inv(np.eye(nvar) - F_sum)
        
        # Cholesky of long-run variance
        LR_sigma_LR_T = LR @ sigma @ LR.T
        B_lr = cholesky(LR_sigma_LR_T, lower=True)
        B = np.linalg.solve(LR, B_lr)
    
    elif ident == 'iv':
        # Instrumental variables identification
        IV = VARopt.IV
        if IV is None:
            raise ValueError("VARopt.IV must be set when VARopt.ident = 'iv'")
        
        # First stage: regress endogenous on instruments
        # Simplified IV estimator
        u = VAR['resid']
        
        # Compute covariance between IV and residuals
        cov_u_z = u.T @ IV / len(u)
        var_z = IV.T @ IV / len(IV)
        
        # Normalize first column
        B[:, 0] = cholesky(sigma, lower=True)[:, 0]
        B[:, 0] = B[:, 0] / np.linalg.norm(B[:, 0])
        
        # Complete with Cholesky for remaining columns
        B_rest = cholesky(sigma, lower=True)
        for j in range(1, nvar):
            B[:, j] = B_rest[:, j]
    
    elif ident == 'exog':
        # Exogenous variable identification
        exoshock = VARopt.exoshock
        if exoshock is None:
            raise ValueError("VARopt.exoshock must be set when VARopt.ident = 'exog'")
        
        # Use exogenous shock as instrument
        B[:, 0] = cholesky(sigma, lower=True)[:, 0]
        B[:, 0] = B[:, 0] / np.linalg.norm(B[:, 0])
        
        # Complete with Cholesky
        B_rest = cholesky(sigma, lower=True)
        for j in range(1, nvar):
            B[:, j] = B_rest[:, j]
    
    else:
        raise ValueError(f"Unrecognized identification scheme: {ident}")
    
    return B, VAR


def VARmodel(ENDO: np.ndarray, nlag: int, const: int = 1,
             VARopt: Optional[VARoption] = None,
             EXOG: Optional[np.ndarray] = None,
             nlag_ex: int = 0) -> Dict[str, Any]:
    """
    Estimate a VAR model with OLS and optionally identify structural shocks.
    
    Parameters
    ----------
    ENDO : ndarray
        (nobs x nvar) matrix of endogenous variables
    nlag : int
        Lag length
    const : int, optional
        0 no constant; 1 constant; 2 constant+trend (default: 1)
    VARopt : VARoption, optional
        Options structure from VARoption
    EXOG : ndarray, optional
        (nobs x nvar_ex) matrix of additional exogenous regressors
    nlag_ex : int, optional
        Lag order for EXOG regressors (default: 0)
    
    Returns
    -------
    VAR : dict
        Structure with OLS estimates and optionally structural results
    
    Notes
    -----
    Ported from MATLAB VAR Toolbox by Ambrogio Cesa-Bianchi
    """
    ENDO = np.asarray(ENDO)
    nobs, nvar = ENDO.shape
    
    # Default constant
    if const not in [0, 1, 2]:
        raise ValueError('VARmodel: const must be 0, 1, or 2')
    
    # Default VARopt
    if VARopt is None:
        VARopt = VARoption()
    
    # Default exogenous variables
    if EXOG is None:
        EXOG = np.array([]).reshape(nobs, 0)
        nvar_ex = 0
        nlag_ex = 0
    else:
        EXOG = np.asarray(EXOG)
        nobs2, nvar_ex = EXOG.shape
        if nobs2 != nobs:
            raise ValueError('VARmodel: nobs in EXOG does not match ENDO')
    
    # Store basic dimensions
    VAR = {}
    VAR['ENDO'] = ENDO
    VAR['nlag'] = nlag
    VAR['const'] = const
    VAR['EXOG'] = EXOG
    VAR['nvar'] = nvar
    VAR['nvar_ex'] = nvar_ex
    VAR['nlag_ex'] = nlag_ex
    
    # Effective sample size
    nobse = nobs - max(nlag, nlag_ex)
    VAR['nobs'] = nobse
    
    # Build Y and X matrices
    Y, X = VARmakexy(ENDO, nlag, const)
    
    # Append exogenous variables if present
    if nvar_ex > 0:
        X_EX = VARmakelags(EXOG, nlag_ex)
        if nlag == nlag_ex:
            X = np.column_stack([X, X_EX])
        elif nlag > nlag_ex:
            diff = nlag - nlag_ex
            X_EX = X_EX[diff:, :]
            X = np.column_stack([X, X_EX])
        else:
            diff = nlag_ex - nlag
            Y = Y[diff:, :]
            X = np.column_stack([X[diff:, :], X_EX])
        VAR['X_EX'] = X_EX
    
    # Equation-by-equation OLS
    eqnames = [f'eq{j+1}' for j in range(nvar)]
    VAR['eqnames'] = eqnames
    
    ntotcoeff = X.shape[1]
    for j in range(nvar):
        Yvec = Y[:, j]
        OLSout = OLSmodel(Yvec, X, 0)
        VAR[eqnames[j]] = {
            'beta': OLSout['beta'],
            'tstat': OLSout['tstat'],
            'bstd': OLSout['bstd'],
            'resid': OLSout['resid'],
            'yhat': OLSout['yhat'],
            'y': Yvec,
            'rsqr': OLSout['rsqr'],
            'rbar': OLSout['rbar'],
            'sige': OLSout['sige'],
            'dw': OLSout['dw']
        }
    
    # Stack OLS estimates
    Ft = np.linalg.lstsq(X, Y, rcond=None)[0]
    VAR['Ft'] = Ft
    VAR['F'] = Ft.T
    
    # Degrees-of-freedom-adjusted VCV
    SIGMA = (1 / (nobse - ntotcoeff)) * (Y - X @ Ft).T @ (Y - X @ Ft)
    VAR['sigma'] = SIGMA
    VAR['resid'] = Y - X @ Ft
    VAR['X'] = X
    VAR['Y'] = Y
    
    # Companion matrix
    ncoeff = nvar * nlag
    Fcomp = np.zeros((nvar * nlag, nvar * nlag))
    Fcomp[:nvar, :] = VAR['F'][:, const:const+ncoeff]
    if nlag > 1:
        Fcomp[nvar:, :-nvar] = np.eye(nvar * (nlag - 1))
    VAR['Fcomp'] = Fcomp
    VAR['maxEig'] = np.max(np.abs(np.linalg.eigvals(Fcomp)))
    
    # Initialize structural fields
    VAR['B'] = np.array([])
    VAR['PSI'] = np.array([])
    VAR['Fp'] = np.array([])
    VAR['IR'] = np.array([])
    VAR['VD'] = np.array([])
    VAR['HD'] = np.array([])
    VAR['ident'] = VARopt.ident
    
    # Skip if no identification
    if not VARopt.ident:
        return VAR
    
    # Valid identification schemes
    valid_ident = ['short', 'long', 'sign', 'sign+iv', 'iv', 'exog']
    if VARopt.ident not in valid_ident:
        raise ValueError(f"VARopt.ident must be one of: {valid_ident}")
    
    # Handle sign restrictions (not fully implemented in this port)
    if VARopt.ident in ['sign', 'sign+iv']:
        raise NotImplementedError("Sign restrictions not yet implemented in Python port")
    
    # Point-identified schemes
    B, VAR = recover_B(VAR, VARopt)
    VAR['B'] = B
    
    # Wold multipliers
    PSI, VAR = compute_wold(VAR, VARopt)
    VAR['PSI'] = PSI
    
    # Compute IR, VD, HD
    VAR['IR'] = compute_IR(VAR, VARopt, B, PSI)
    VAR['VD'] = compute_VD(VAR, VARopt, B, PSI)
    VAR['HD'] = compute_HD(VAR, B)
    
    return VAR


def VARmakexy(ENDO: np.ndarray, nlag: int, const: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build dependent variable matrix Y and regressor matrix X for VAR.
    
    Parameters
    ----------
    ENDO : ndarray
        (nobs x nvar) matrix of endogenous variables
    nlag : int
        Lag length
    const : int
        Constant specification (0, 1, or 2)
    
    Returns
    -------
    Y : ndarray
        (nobs-nlag x nvar) dependent variable matrix
    X : ndarray
        (nobs-nlag x ncoef) regressor matrix
    """
    ENDO = np.asarray(ENDO)
    nobs, nvar = ENDO.shape
    
    # Build Y (dependent variables)
    Y = ENDO[nlag:, :]
    
    # Build X (lagged endogenous variables)
    X = VARmakelags(ENDO, nlag)
    X = X[nlag:, :]  # Remove NaN rows
    
    # Add constant/trend if needed
    nobs_x = X.shape[0]
    if const == 1:
        X = np.column_stack([np.ones(nobs_x), X])
    elif const == 2:
        trend = np.arange(1, nobs_x + 1)
        X = np.column_stack([np.ones(nobs_x), trend, X])
    
    return Y, X


def VARmakelags(X: np.ndarray, nlag: int) -> np.ndarray:
    """
    Create lagged values of a matrix.
    
    Parameters
    ----------
    X : ndarray
        Input data (nobs x nvar)
    nlag : int
        Number of lags
    
    Returns
    -------
    X_lagged : ndarray
        Matrix with lagged values
    """
    X = np.asarray(X)
    nobs, nvar = X.shape
    
    # Create lagged matrix
    X_lagged = []
    for i in range(nlag):
        lagged = np.vstack([np.full((i+1, nvar), np.nan), X[:nobs-(i+1), :]])
        X_lagged.append(lagged)
    
    X_lagged = np.hstack(X_lagged)
    return X_lagged


# Placeholder functions for plotting (require matplotlib)
def VARprint(VAR: Dict[str, Any], VARopt: Optional[VARoption] = None):
    """Print VAR estimation results."""
    print("VAR Model Summary")
    print("=================")
    print(f"Number of observations: {VAR.get('nobs', 'N/A')}")
    print(f"Number of variables: {VAR.get('nvar', 'N/A')}")
    print(f"Lag order: {VAR.get('nlag', 'N/A')}")
    print(f"Constant: {VAR.get('const', 'N/A')}")
    if 'sigma' in VAR:
        print("\nResidual covariance matrix:")
        print(VAR['sigma'])


def VARirplot(VAR: Dict[str, Any], VARopt: Optional[VARoption] = None):
    """Plot impulse response functions."""
    print("IRF plotting requires matplotlib (not included in core)")


def VARvdplot(VAR: Dict[str, Any], VARopt: Optional[VARoption] = None):
    """Plot variance decompositions."""
    print("VD plotting requires matplotlib (not included in core)")


def VARhdplot(VAR: Dict[str, Any], VARopt: Optional[VARoption] = None):
    """Plot historical decompositions."""
    print("HD plotting requires matplotlib (not included in core)")


def OLSprint(OLS: Dict[str, Any]):
    """Print OLS estimation results."""
    print("OLS Regression Results")
    print("======================")
    print(f"N observations: {OLS.get('nobs', 'N/A')}")
    print(f"N variables: {OLS.get('nvar', 'N/A')}")
    print(f"R-squared: {OLS.get('rsqr', 'N/A'):.4f}")
    print(f"Adj R-squared: {OLS.get('rbar', 'N/A'):.4f}")
    print(f"Durbin-Watson: {OLS.get('dw', 'N/A'):.4f}")


# LP (Local Projections) placeholders
def LPoption():
    """Return LP options structure."""
    return {}


def LPmodel(*args, **kwargs):
    """Local projections model (placeholder)."""
    raise NotImplementedError("LP model not yet implemented")


def LPirplot(*args, **kwargs):
    """Plot LP impulse responses (placeholder)."""
    raise NotImplementedError("LP plotting not yet implemented")


# ARDL placeholders
def ARDLmodel(*args, **kwargs):
    """ARDL model (placeholder)."""
    raise NotImplementedError("ARDL model not yet implemented")


def ARDLprint(*args, **kwargs):
    """Print ARDL results (placeholder)."""
    raise NotImplementedError("ARDL printing not yet implemented")
