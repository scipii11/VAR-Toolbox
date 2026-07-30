# VAR Toolbox - Python Port

A Python implementation of the MATLAB VAR Toolbox for Vector Autoregression (VAR) analysis.

## Overview

This library provides tools for estimating and analyzing Vector Autoregression (VAR) models, including:

- VAR model estimation with OLS
- Structural identification schemes (short-run, long-run restrictions)
- Impulse Response Functions (IRF)
- Forecast Error Variance Decompositions (FEVD)
- Historical Decompositions (HD)
- Auxiliary statistical functions

## Installation

```bash
pip install numpy scipy
```

Then use the library directly from the `vartoolbox` directory.

## Quick Start

```python
import numpy as np
from vartoolbox import VARoption, VARmodel, VARprint

# Generate sample data
np.random.seed(42)
nobs = 100
nvar = 3
Y = np.random.randn(nobs, nvar)

# Set options
VARopt = VARoption()
VARopt.ident = 'short'  # Short-run Cholesky identification
VARopt.nsteps = 20      # Number of horizons for IRF/FEVD

# Estimate VAR model
var_result = VARmodel(Y, nlag=2, const=1, VARopt=VARopt)

# Print results
VARprint(var_result)

# Access impulse responses
IR = var_result['IR']  # Shape: (nsteps, nvar, nvar)
VD = var_result['VD']  # Shape: (nsteps, nvar, nvar)
HD = var_result['HD']  # Historical decomposition
```

## API Reference

### Core Functions

#### `VARoption()`
Returns a dataclass with default options for VAR analysis.

Key attributes:
- `ident`: Identification scheme ('', 'short', 'long', 'iv', 'exog')
- `nsteps`: Number of horizons for IRF/FEVD (default: 40)
- `impact`: Shock size (0 = one std dev, 1 = unit shock)
- `recurs`: MA representation ('wold' or 'comp')
- `inference`: Bootstrap inference flag (not yet implemented)

#### `VARmodel(ENDO, nlag, const=1, VARopt=None, EXOG=None, nlag_ex=0)`
Estimates a VAR model.

Parameters:
- `ENDO`: (nobs × nvar) matrix of endogenous variables
- `nlag`: Lag length
- `const`: Constant specification (0=none, 1=constant, 2=constant+trend)
- `VARopt`: Options structure from VARoption
- `EXOG`: Additional exogenous regressors
- `nlag_ex`: Lag order for exogenous variables

Returns a dictionary containing:
- Model estimates (coefficients, residuals, covariance matrix)
- IRF, FEVD, and HD if identification is specified

#### `OLSmodel(y, x, const=1, nlag_nw=None)`
Performs OLS regression with various standard error options.

Returns a dictionary with:
- `beta`: Coefficient estimates
- `bstd`: Standard errors
- `tstat`: t-statistics
- `rsqr`, `rbar`: R-squared and adjusted R-squared
- `dw`: Durbin-Watson statistic
- `bstd_HW`: Huber-White robust SEs
- `bstd_NW`: Newey-West HAC SEs

### Auxiliary Functions

- `ols(y, x)`: Simple OLS regression
- `tdis_prb(x, n)`: T-distribution probability
- `tdis_inv(p, a)`: Inverse T-distribution CDF
- `beta_inv(p, a, b)`: Inverse Beta CDF
- `beta_pdf(x, a, b)`: Beta PDF
- `trimr(x, n1, n2)`: Trim rows from matrix
- `lag(x, n)`: Create lagged values
- `adf(y, lags, trend)`: Augmented Dickey-Fuller test

### Statistics Module

- `MovAvg(x, window, center)`: Moving average
- `MovStd(x, window, center)`: Moving standard deviation
- `SummStats(x)`: Summary statistics
- `CorrTable(x, y)`: Correlation matrix
- `CrossCorrelation(x, y, maxlag)`: Cross-correlation function
- `censor(x, lower, upper)`: Censor values outside bounds

### Utilities Module

- `vec(x)`: Vectorize matrix (column-wise)
- `rows(x)`, `cols(x)`: Array dimensions
- `NaN2Num(x, value)`: Replace NaN with value
- `Num2NaN(x, value)`: Replace value with NaN
- `CommonSample(*args)`: Return arrays with common non-NaN sample
- `datatreat(data, treat_missing, fill_value)`: Handle missing data

## Identification Schemes

### Short-Run Restrictions (`ident='short'`)
Uses Cholesky decomposition of the residual covariance matrix. Assumes a recursive causal ordering of variables.

### Long-Run Restrictions (`ident='long'`)
Imposes restrictions on the long-run impact matrix. Uses the Blanchard-Quah approach.

### Instrumental Variables (`ident='iv'`)
Uses external instruments to identify structural shocks. Requires setting `VARopt.IV`.

### Exogenous Shock (`ident='exog'`)
Uses an observed exogenous shock variable. Requires setting `VARopt.exoshock`.

## Limitations (vs. MATLAB Original)

The following features are not yet implemented in this Python port:

1. **Sign Restrictions** (`ident='sign'` or `'sign+iv'`): The rotation-based sign restriction methodology
2. **Bootstrap Inference**: Confidence bands via bootstrap (`VARopt.inference=1`)
3. **Plotting Functions**: IRF, VD, and HD plotting (placeholders only)
4. **Local Projections**: LP model estimation
5. **ARDL Models**: Autoregressive Distributed Lag models
6. **Figure Export**: MATLAB-style figure generation

## Differences from MATLAB

1. **Data Structures**: Returns dictionaries instead of MATLAB structs
2. **Indexing**: Python uses 0-based indexing (MATLAB uses 1-based)
3. **Array Operations**: Uses NumPy broadcasting instead of MATLAB's implicit expansion
4. **Random Numbers**: Uses NumPy's random number generator

## Dependencies

- NumPy (≥1.20)
- SciPy (≥1.7)

## License

This is a Python port of the VAR Toolbox by Ambrogio Cesa-Bianchi.
Original MATLAB code copyright belongs to the original author.

## Citation

If you use this library in your research, please cite the original MATLAB toolbox:

Cesa-Bianchi, A. (2026). VAR Toolbox [MATLAB]. Available at: [original repository]

## Contributing

Contributions are welcome! Please feel free to submit issues and pull requests.
