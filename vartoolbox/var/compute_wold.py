"""
compute_wold - Compute the Wold moving-average multiplier matrices.
"""

import numpy as np
from typing import Dict, Any, Tuple


def compute_wold(VAR: Dict[str, Any], VARopt: Any) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Compute the Wold moving-average multiplier matrices PSI(:,:,h) for
    h = 1, ..., nsteps and store the lag-polynomial matrices in VAR.Fp.
    
    Parameters
    ----------
    VAR : dict
        Structure from VARmodel OLS estimation
    VARopt : VARoption
        Options structure; relevant field: VARopt.nsteps
    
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
    # Unpack parameters
    nsteps = VARopt.nsteps
    nvar = VAR['nvar']
    nlag = VAR['nlag']
    
    # Pre-allocate PSI and Fp arrays; set column offset past the deterministic block
    PSI = np.zeros((nvar, nvar, nsteps))
    VAR['Fp'] = np.zeros((nvar, nvar, nlag))
    I = VAR['const']  # first column of the lag-1 block in VAR.F
    
    # Extract lag-polynomial matrices
    for ii in range(nsteps):
        if ii < nlag:
            VAR['Fp'][:, :, ii] = VAR['F'][:, I:I+nvar]
        else:
            VAR['Fp'][:, :, ii] = np.zeros((nvar, nvar))
        
        # Advance the column pointer by one block of nvar columns
        I = I + nvar
    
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
