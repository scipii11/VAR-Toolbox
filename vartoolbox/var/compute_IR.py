"""
compute_IR - Compute impulse response functions.
"""

import numpy as np
from typing import Dict, Any


def compute_IR(VAR: Dict[str, Any], VARopt: Any, 
               B: np.ndarray, PSI: np.ndarray) -> np.ndarray:
    """
    Compute impulse response functions given an estimated VAR, an identified
    structural impact matrix B, and the Wold multipliers PSI.
    
    Parameters
    ----------
    VAR : dict
        Structure from VARmodel OLS estimation
    VARopt : VARoption
        Options structure; relevant fields:
            VARopt.nsteps: number of horizons
            VARopt.impact: 0 = one-std-dev shock; 1 = unit shock
            VARopt.shut:   variable index to shut down (0 = none)
            VARopt.recurs: 'wold' (default) or 'comp' (companion)
    B : ndarray
        (nvar x nvar) structural impact matrix from recover_B
    PSI : ndarray
        (nvar x nvar x nsteps) Wold multipliers from compute_wold
    
    Returns
    -------
    IR : ndarray
        (nsteps x nvar x nvar) impulse responses;
        IR(h, variable, shock) is the response of variable at horizon h
        to a unit structural shock
    
    Notes
    -----
    Ported from MATLAB VAR Toolbox by Ambrogio Cesa-Bianchi
    """
    # Unpack parameters
    nsteps = VARopt.nsteps
    impact = VARopt.impact
    shut = VARopt.shut
    recurs = VARopt.recurs
    nvar = VAR['nvar']
    Fcomp = VAR['Fcomp']
    
    # Pre-allocate output array with NaN so incomplete runs are detectable
    IR = np.full((nsteps, nvar, nvar), np.nan)
    
    # Compute impulse responses
    for mm in range(nvar):
        # Zero out the row of Fcomp for the shut-down variable if requested
        Fcomp_work = Fcomp.copy()
        if shut != 0:
            Fcomp_work[shut-1, :] = 0
        
        # Build the structural impulse vector for shock mm
        impulse = np.zeros((nvar, 1))
        if impact == 0:
            impulse[mm] = 1
        elif impact == 1:
            impulse[mm] = 1 / B[mm, mm]
        else:
            raise ValueError('VARopt.impact must be 0 (one std dev) or 1 (unit shock).')
        
        # Compute the response path
        response = np.zeros((nvar, nsteps))
        response[:, 0] = (B @ impulse).flatten()
        if shut != 0:
            response[shut-1, 0] = 0
        
        if recurs == 'wold':
            for kk in range(2, nsteps + 1):
                response[:, kk-1] = (PSI[:, :, kk-1] @ B @ impulse).flatten()
        elif recurs == 'comp':
            for kk in range(2, nsteps + 1):
                FcompN = np.linalg.matrix_power(Fcomp_work, kk-1)
                response[:, kk-1] = (FcompN[:nvar, :nvar] @ B @ impulse).flatten()
        
        IR[:, :, mm] = response.T
    
    return IR
