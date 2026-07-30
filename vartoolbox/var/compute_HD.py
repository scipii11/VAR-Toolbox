"""
compute_HD - Compute historical decompositions.
"""

import numpy as np
from typing import Dict, Any


def compute_HD(VAR: Dict[str, Any], B: np.ndarray) -> Dict[str, Any]:
    """
    Compute historical decompositions (HDs): the contribution of each
    structural shock and each deterministic component to the historical
    path of each endogenous variable.
    
    Parameters
    ----------
    VAR : dict
        Structure from VARmodel OLS estimation
    B : ndarray
        (nvar x nvar) structural impact matrix from recover_B
    
    Returns
    -------
    HD : dict
        Structure with fields (all in levels, NaN-padded for lag periods):
            .shock  [(nobs+nlag) x nvar x nvar] contribution of each shock
            .init   [(nobs+nlag) x nvar]        contribution of initial conditions
            .const  [(nobs+nlag) x nvar]        contribution of constant
            .trend  [(nobs+nlag) x nvar]        contribution of linear trend
            .exo    [(nobs+nlag) x nvar x nvar_ex] contribution of exogenous vars
            .endo   [(nobs+nlag) x nvar]        total (sum of all components)
    
    Notes
    -----
    Ported from MATLAB VAR Toolbox by Ambrogio Cesa-Bianchi
    """
    # Unpack parameters
    Fcomp = VAR['Fcomp']
    const = VAR['const']
    F = VAR['F'].T  # Transpose to match MATLAB's Ft'
    nvar = VAR['nvar']
    nvar_ex = VAR.get('nvar_ex', 0)
    nvarXeq = VAR['nvar'] * VAR['nlag']
    nlag = VAR['nlag']
    Y = VAR['Y']
    X = VAR['X'][:, const:nvarXeq+const]
    nobs = Y.shape[0]
    
    # Structural shocks: eps(shock, time) = B^{-1} * u(time, var)'
    eps = np.linalg.solve(B, VAR['resid'].T)
    B_big = np.zeros((nvarXeq, nvar))
    B_big[:nvar, :] = B
    Icomp = np.hstack([np.eye(nvar), np.zeros((nvar, (nlag-1)*nvar))])
    
    # Structural shock contributions
    HDshock_big = np.zeros((nlag*nvar, nobs+1, nvar))
    HDshock = np.zeros((nvar, nobs+1, nvar))
    for j in range(nvar):
        eps_big = np.zeros((nvar, nobs+1))
        eps_big[j, 1:] = eps[j, :]
        for i in range(1, nobs+1):
            HDshock_big[:, i, j] = B_big @ eps_big[:, i] + Fcomp @ HDshock_big[:, i-1, j]
            HDshock[:, i, j] = Icomp @ HDshock_big[:, i, j]
    
    # Initial conditions
    HDinit_big = np.zeros((nlag*nvar, nobs+1))
    HDinit = np.zeros((nvar, nobs+1))
    HDinit_big[:, 0] = X[0, :].T
    HDinit[:, 0] = Icomp @ HDinit_big[:, 0]
    for i in range(1, nobs+1):
        HDinit_big[:, i] = Fcomp @ HDinit_big[:, i-1]
        HDinit[:, i] = Icomp @ HDinit_big[:, i]
    
    # Constant contribution
    HDconst_big = np.zeros((nlag*nvar, nobs+1))
    HDconst = np.zeros((nvar, nobs+1))
    CC = np.zeros((nlag*nvar, 1))
    if const > 0:
        CC[:nvar, :] = F[:, 0:1]
        for i in range(1, nobs+1):
            HDconst_big[:, i] = CC + Fcomp @ HDconst_big[:, i-1]
            HDconst[:, i] = Icomp @ HDconst_big[:, i]
    
    # Linear trend contribution
    HDtrend_big = np.zeros((nlag*nvar, nobs+1))
    HDtrend = np.zeros((nvar, nobs+1))
    TT = np.zeros((nlag*nvar, 1))
    if const > 1:
        TT[:nvar, :] = F[:, 1:2]
        for i in range(1, nobs+1):
            HDtrend_big[:, i] = TT * (i-1) + Fcomp @ HDtrend_big[:, i-1]
            HDtrend[:, i] = Icomp @ HDtrend_big[:, i]
    
    # Exogenous variable contributions
    HDexo_big = np.zeros((nlag*nvar, nobs+1))
    HDexo = np.zeros((nvar, nobs+1, nvar_ex))
    EXO = np.zeros((nlag*nvar, nvar_ex * (VAR.get('nlag_ex', 0)+1)))
    if nvar_ex > 0:
        for ii in range(nvar_ex):
            HDexo_big[:] = 0
            VARexo = VAR.get('X_EX', np.array([]))
            if VARexo.size > 0 and ii < VARexo.shape[1]:
                VARexo = VARexo[:, ii:ii+1]
            else:
                VARexo = np.zeros((nobs, 1))
            
            if nvar_ex > 0 and ii < nvar_ex:
                offset = nvar*nlag + const + VAR.get('ncoeff_es', 0) + ii
                if offset < F.shape[1]:
                    EXO[:nvar, ii:ii+1] = F[:, offset:offset+1]
            
            for i in range(1, nobs+1):
                HDexo_big[:, i] = EXO[:, ii:ii+1] * VARexo[i-1, 0] + Fcomp @ HDexo_big[:, i-1]
                HDexo[:, i, ii] = Icomp @ HDexo_big[:, i]
    
    # Total and reshape output
    HDendo = HDinit + HDconst + HDtrend + np.sum(HDexo, axis=2) + np.sum(HDshock, axis=2)
    
    # Reshape to (nobs+nlag x nvar x nshock) with NaN padding over lag periods
    HD = {}
    HD['shock'] = np.zeros((nobs+nlag, nvar, nvar))
    for i in range(nvar):
        for j in range(nvar):
            HD['shock'][:, j, i] = np.concatenate([
                np.full(nlag, np.nan), 
                HDshock[i, 1:, j]
            ])
    
    HD['init'] = np.vstack([np.full((nlag-1, nvar), np.nan), HDinit[:, :].T])
    HD['const'] = np.vstack([np.full((nlag, nvar), np.nan), HDconst[:, 1:].T])
    HD['trend'] = np.vstack([np.full((nlag, nvar), np.nan), HDtrend[:, 1:].T])
    
    HD['exo'] = np.zeros((nobs+nlag, nvar, nvar_ex))
    for i in range(nvar_ex):
        HD['exo'][:, :, i] = np.vstack([np.full((nlag, nvar), np.nan), HDexo[:, 1:, i].T])
    
    HD['endo'] = np.vstack([np.full((nlag, nvar), np.nan), HDendo[:, 1:].T])
    
    return HD
