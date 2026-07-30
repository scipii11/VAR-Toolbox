"""
VARoption - Set default options for VAR analysis.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List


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
