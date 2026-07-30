"""
compute_VD - Compute forecast error variance decompositions.
"""

import numpy as np
from typing import Dict, Any


def compute_VD(VAR: Dict[str, Any], VARopt: Any, 
               B: np.ndarray, PSI: np.ndarray) -> np.ndarray:
    """
    Compute forecast error variance decompositions (FEVDs) given an
    estimated VAR, an identified structural impact matrix B, and the Wold
    multipliers PSI.
    
    Parameters
    ----------
    VAR : dict
        Structure from VARmodel OLS estimation
    VARopt : VARoption
        Options structure; relevant field: VARopt.nsteps
    B : ndarray
        (nvar x nvar) structural impact matrix from recover_B
    PSI : ndarray
        (nvar x nvar x nsteps) Wold multipliers from compute_wold
    
    Returns
    -------
    VD : ndarray
        (nsteps x nvar x nvar) variance decompositions in percent;
        VD(h, shock, variable) is the share of the h-step forecast error
        variance of variable explained by shock (in percent)
    
    Notes
    -----
    Ported from MATLAB VAR Toolbox by Ambrogio Cesa-Bianchi
    """
    # Unpack parameters
    nsteps = VARopt.nsteps
    nvar = VAR['nvar']
    sigma = VAR['sigma']
    
    # Pre-allocate output array and intermediate MSE accumulation arrays
    VD = np.zeros((nsteps, nvar, nvar))
    MSE = np.zeros((nvar, nvar, nsteps))
    MSE_shock = np.zeros((nvar, nvar, nsteps))
    
    # Total h-step forecast error MSE: recursive formula (does not depend on ii)
    MSE[:, :, 0] = sigma
    for nn in range(1, nsteps):
        MSE[:, :, nn] = MSE[:, :, nn-1] + PSI[:, :, nn] @ sigma @ PSI[:, :, nn].T
    
    for ii in range(nvar):
        # MSE attributable to shock ii alone
        MSE_shock[:, :, 0] = np.outer(B[:, ii], B[:, ii])
        for nn in range(1, nsteps):
            MSE_shock[:, :, nn] = MSE_shock[:, :, nn-1] + \
                                  PSI[:, :, nn] @ MSE_shock[:, :, 0] @ PSI[:, :, nn].T
        
        # FEVD: diagonal share of MSE attributable to shock ii
        with np.errstate(divide='ignore', invalid='ignore'):
            FECD = MSE_shock[:nvar, :nvar, :] / MSE[:nvar, :nvar, :]
        
        for nn in range(nsteps):
            for kk in range(nvar):
                VD[nn, ii, kk] = 100 * FECD[kk, kk, nn]
    
    return VD
