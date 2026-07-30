"""
recover_B - Recover the structural impact matrix B.
"""

import numpy as np
from scipy.linalg import cholesky, qr
from typing import Dict, Any, Tuple


def recover_B(VAR: Dict[str, Any], VARopt: Any) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Recover the structural impact matrix B from the reduced-form VCV under
    the identification scheme specified in VARopt.ident.
    
    Parameters
    ----------
    VAR : dict
        Structure from VARmodel OLS estimation
    VARopt : VARoption
        Options structure; relevant fields:
            VARopt.ident = 'short' | 'long' | 'iv' | 'exog'
            VARopt.IV = instrument matrix (required for ident='iv')
            VARopt.exoshock = exogenous shock variable (required for ident='exog')
            VARopt.nlag_exoshock = lag order for exoshock [dflt = 0]
    
    Returns
    -------
    B : ndarray
        (nvar x nvar) structural impact matrix
    VAR : dict
        Updated with .FirstStage, .sigma_b (iv only)
    
    Notes
    -----
    Ported from MATLAB VAR Toolbox by Ambrogio Cesa-Bianchi
    """
    # Unpack parameters
    ident = VARopt.ident
    sigma = VAR['sigma']
    Fcomp = VAR['Fcomp']
    nvar = VAR['nvar']
    
    if ident == 'short':
        # Cholesky decomposition: zero contemporaneous restrictions
        try:
            L = cholesky(sigma, lower=True)
            B = L
        except np.linalg.LinAlgError:
            raise ValueError('VCV is not positive definite')
    
    elif ident == 'long':
        # Long-run Cholesky: zero long-run restrictions (Blanchard-Quah)
        Finf_big = np.linalg.inv(np.eye(len(Fcomp)) - Fcomp)
        Finf = Finf_big[:nvar, :nvar]
        D = cholesky(Finf @ sigma @ Finf.T, lower=True)
        B = np.linalg.solve(Finf, D)
    
    elif ident == 'iv':
        # External instrument (proxy SVAR): two-stage regression approach
        IV = VARopt.IV
        if IV is None:
            raise ValueError("VARopt.IV must be set when ident='iv'")
        
        up = VAR['resid'][:, 0]
        uq = VAR['resid'][:, 1:]
        
        # Align instrument sample with the residual sample
        nlag = VAR.get('nlag', 0)
        if len(IV) > nlag:
            IV_aligned = IV[nlag:, :]
        else:
            raise ValueError("IV too short for lag trimming")
        
        # Find common sample
        aux_data = np.column_stack([up, IV_aligned])
        mask = ~np.any(np.isnan(aux_data), axis=1)
        aux = aux_data[mask, :]
        
        p = aux[:, 0]
        n_trim = len(up) - len(p)
        q = uq[-len(p):, :]
        pq = np.column_stack([p, q])
        Z_iv = aux[:, 1:]
        
        # First stage: project instrumented residual onto IV
        from vartoolbox.var.OLSmodel import OLSmodel
        FirstStage = OLSmodel(p, Z_iv, const=0)
        p_hat = FirstStage['yhat']
        
        # Second stage: recover ratios of structural impact coefficients
        Biv = np.zeros(nvar)
        Biv[0] = 1
        sqsp = np.zeros(q.shape[0])
        
        for ii in range(1, nvar):
            SecondStage = OLSmodel(q[:, ii-1], p_hat, const=0)
            Biv[ii] = SecondStage['beta'][0] if hasattr(SecondStage['beta'], '__len__') else SecondStage['beta']
            sqsp[ii-1] = Biv[ii]
        
        # Normalize by shock size (Gertler-Karadi 2015, footnote 4)
        ntotcoeff = Z_iv.shape[1]
        pq_centered = pq - np.mean(pq, axis=0)
        sigma_b = (1 / (len(pq) - ntotcoeff)) * (pq_centered.T @ pq_centered)
        s21s11 = sqsp.reshape(-1, 1)
        S11 = sigma_b[0, 0]
        S21 = sigma_b[1:, 0:1]
        S22 = sigma_b[1:, 1:]
        Q = s21s11 @ S11 @ s21s11.T - (S21 @ s21s11.T + s21s11 @ S21.T) + S22
        sp = np.sqrt(S11 - (S21 - s21s11 * S11).T @ np.linalg.solve(Q, S21 - s21s11 * S11))
        
        # Handle sign
        first_stage_beta = FirstStage['beta'][0] if hasattr(FirstStage['beta'], '__len__') else FirstStage['beta']
        Biv = Biv * sp * np.sign(first_stage_beta)
        
        # Complete B
        B = complete_B(Biv.reshape(-1, 1), sigma, nvar)
        VAR['FirstStage'] = FirstStage
        VAR['sigma_b'] = sigma_b
    
    elif ident == 'exog':
        # Exogenous variable: first column of B scaled to a one-std-dev shock
        exo = VARopt.exoshock
        if exo is None:
            raise ValueError("VARopt.exoshock must be set when ident='exog'")
        
        exo_clean = exo[~np.isnan(exo)]
        b1 = VAR['F'][:, VAR['const'] + VAR.get('ncoeff', 0)] * np.std(exo_clean)
        B = complete_B(b1.reshape(-1, 1), sigma, nvar)
    
    else:
        raise ValueError(f"recover_B: ident = '{ident}' not recognised. "
                        f"Choose: short, long, iv, exog.")
    
    return B, VAR


def complete_B(b1: np.ndarray, sigma: np.ndarray, nvar: int) -> np.ndarray:
    """
    Complete a single identified impact column b1 to a full invertible B via
    Cholesky-QR, so that B*B' = sigma exactly and B(:,1) = b1 exactly.
    """
    P = cholesky(sigma, lower=True)  # lower-triangular Cholesky factor: P*P' = sigma
    q1 = np.linalg.solve(P, b1)       # express b1 in Cholesky basis
    q1 = q1 / np.linalg.norm(q1)      # normalize defensively
    
    # Complete q1 to orthonormal basis Q
    Q, _ = qr(np.hstack([q1, np.eye(nvar)]))
    
    # Ensure Q(:,1) = q1, not -q1
    if Q[:, 0].T @ q1.flatten() < 0:
        Q[:, 0] = -Q[:, 0]
    
    B = P @ Q  # B*B' = P*Q*Q'*P' = P*P' = sigma (exactly)
    B[:, 0:1] = b1  # restore exact b_1 to preserve IRFs for shock 1
    
    return B
