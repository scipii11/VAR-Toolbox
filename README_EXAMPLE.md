# VAR Toolbox Python - Example Usage

This example demonstrates how to use the converted Python VAR (Vector Autoregression) toolbox with long-run identification restrictions.

## Files

- `var_example.py` - Complete working example script
- `impulse_responses.png` - Generated IRF plot (created when running the example)

## Requirements

```bash
pip install numpy matplotlib scipy
```

## Running the Example

```bash
python var_example.py
```

## What the Example Does

1. **Generates Synthetic Data**: Creates a 3-variable VAR(1) process with 500 observations
2. **Estimates VAR Model**: Fits a VAR(1) model using OLS
3. **Applies Long-Run Identification**: Uses Blanchard-Quah type restrictions (lower triangular long-run multiplier matrix)
4. **Computes Impulse Responses**: Calculates 15-step ahead impulse response functions
5. **Visualizes Results**: Creates a 3x3 grid of IRF plots
6. **Validates Restrictions**: Checks that the long-run multiplier matrix satisfies the imposed restrictions

## Key Output

The script produces:
- Estimated VAR coefficients
- Structural impact matrix (B matrix)
- Impulse response tensor (15 × 3 × 3)
- Diagnostic statistics (determinant, condition number)
- Long-run multiplier matrix verification
- Visualization saved as `impulse_responses.png`

## Code Structure

```python
from vartoolbox.var import VARmodel, VARoption

# Create options
VARopt = VARoption()
VARopt.ident = 'long'  # Long-run identification
VARopt.nsteps = 15     # IRF horizon

# Estimate model (automatically computes B, IRFs, FEVDs)
VAR = VARmodel(data, lags=1, const=1, VARopt=VARopt)

# Access results
B_matrix = VAR['B']      # Structural impact matrix
IRFs = VAR['IR']         # Impulse responses (nsteps × nvar × nvar)
FEVD = VAR['VD']         # Variance decompositions
```

## Identification Schemes Supported

- `'short'` - Short-run Cholesky identification
- `'long'` - Long-run restrictions (Blanchard-Quah)
- `'iv'` - Instrumental variables
- `'exog'` - Exogenous shock identification
- `'sign'` - Sign restrictions (not yet implemented)
- `'sign+iv'` - Sign restrictions with IV (not yet implemented)

## Notes

This example uses synthetic data for demonstration. For real applications:
1. Replace the synthetic data generation with your actual time series data
2. Ensure your data is stationary or appropriately transformed
3. Choose appropriate lag length using information criteria
4. Verify that the identification scheme is appropriate for your economic question
