# Classical methods

The final solver integrates left and right Riccati branches with `solve_ivp`/DOP853 and matches `kappa` and `q`. A bounded trust-region reflective least-squares search uses a three-point numerical Jacobian. The final root configuration has tolerance `1e-8`, `max_nfev=100`, `cr>=0`, `ci>0`, and upper `ci=0.20`.

Five fallback integration settings are tried, starting with extent 20, matching point 1, step 0.5, `rtol=1e-9`, `atol=1e-11`, then stricter or shifted settings. Root convergence and physical agreement are separate outcomes. Mode reconstruction is nominally/strictly certified before S8. The replay adapter reuses a frozen eigenvalue and pinned historical modules; it is not a new root search.
