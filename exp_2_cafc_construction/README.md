# Deterministic CAFC construction

`construct.py` reproduces **Appendix C.4 and Figure 6**: a width-2 Grassmann residual construction evaluated on a univariate read-direction slice. No training, external data, GPU or random seed is required.

From the repository root:

```bash
python exp_2_cafc_construction/construct.py --out-dir results/cafc
```

Outputs:

- `results/cafc/cafc_construction_rate.pdf`: the error-versus-depth panel and the smooth/BV approximation panels at depths 4, 16, 64 and 256.
- `results/cafc/results.json`: target definitions, tested depths, numerical errors and fitted log-log slopes.

The construction uses rank-1 orthogonal projectors in `Gr(1,2)`, a fixed inner scalar gate of 1, an outer scalar gate per block, and `theta=pi/3`. On `x_init=(0,y)`, the readout is `g(0) + w1.T @ (state - x_init)`. Each approximant is a continuous piecewise-linear interpolant.

The two targets on `[0,1]` are:

- Smooth: `0.5 + 0.15*sin(2*pi*y) + 0.10*sin(10*pi*y)`.
- BV: initial value 0.25, jumps at `[0.11, 0.23, 0.34, 0.47, 0.58, 0.71, 0.83]`, with increments `[0.20, -0.15, 0.30, -0.25, 0.20, -0.20, 0.10]`.

On the 8,192-point evaluation grid, the fit over depths **8, 16, 32, 64, 128 and 256** gives slopes approximately **−1.9147705** for the smooth target and **−0.9556553** for the BV target. Figure 6 also shows depth 4 to illustrate undersampling, but excludes it from the fitted slope.

These are univariate interpolation rates. This experiment does not test a multidimensional depth rate for the general CAFC theorem. `--theta` allows a different construction angle, but the command above is the paper configuration. The full deterministic command is itself an inexpensive CPU check.
