| level | subsonic | supersonic | status |
|---|---|---|---|
| matching residual | normalized complex Riccati residual | same core implementation | verified core |
| integrator | DOP853 | DOP853 | same |
| optimizer | TRF, central 3-point Jacobian | TRF, central 3-point Jacobian | same family |
| spectral variables | log(ci), cr=0 | (cr, ci), cr>=0 | physical/branch adaptation |
| ci bounds | 1e-12 < ci <= 1 | 1e-12 < ci <= 0.20 | different |
| fallbacks | up to five starts; first certified | up to five starts; first certified | same policy |
| root certificate | fresh residual <=1e-8 | fresh residual <=1e-8 | same threshold |
| modal reconstruction | fixed root; nominal/strict | fixed root; nominal/strict | same principle |
