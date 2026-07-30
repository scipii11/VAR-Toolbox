"""
VAR Toolbox - Python Implementation
A Python library for Vector Autoregression (VAR) analysis.

This is a Python port of the MATLAB VAR Toolbox by Ambrogio Cesa-Bianchi.
"""

__version__ = "4.0.0"
__author__ = "Ambrogio Cesa-Bianchi (original MATLAB), Python port"
__email__ = "ambrogiocesabianchi@gmail.com"

from .var import (
    VARoption,
    VARmodel,
    VARprint,
    VARirplot,
    VARvdplot,
    VARhdplot,
    OLSmodel,
    OLSprint,
    LPmodel,
    LPoption,
    LPirplot,
    ARDLmodel,
    ARDLprint,
)

from .stats import (
    CorrTable,
    CrossCorrelation,
    MovAvg,
    MovStd,
    SummStats,
    censor,
)

from .utils import (
    CommonSample,
    NaN2Num,
    Num2NaN,
    datatreat,
    vec,
    rows,
    cols,
)

from .auxiliary import (
    ols,
    adf,
    lag,
    tdis_inv,
    tdis_prb,
    beta_inv,
    beta_pdf,
    trimr,
)

__all__ = [
    # VAR module
    "VARoption",
    "VARmodel",
    "VARprint",
    "VARirplot",
    "VARvdplot",
    "VARhdplot",
    "OLSmodel",
    "OLSprint",
    "LPmodel",
    "LPoption",
    "LPirplot",
    "ARDLmodel",
    "ARDLprint",
    # Stats module
    "CorrTable",
    "CorrUnbalanced",
    "CrossCorrelation",
    "MovAvg",
    "MovStd",
    "SummStats",
    "censor",
    # Utils module
    "CommonSample",
    "NaN2Num",
    "Num2NaN",
    "datatreat",
    "vec",
    "rows",
    "cols",
    # Auxiliary module
    "ols",
    "adf",
    "lag",
    "tdis_inv",
    "tdis_prb",
    "beta_inv",
    "beta_pdf",
    "trimr",
]
