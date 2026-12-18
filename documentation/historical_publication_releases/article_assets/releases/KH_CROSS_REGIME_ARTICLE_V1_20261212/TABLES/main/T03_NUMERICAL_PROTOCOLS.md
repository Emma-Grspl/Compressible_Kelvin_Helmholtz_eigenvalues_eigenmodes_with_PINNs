| level | subsonic | supersonic | status |
|---|---|---|---|
| ODE and matching residual | Riccati; [Delta kappa, Delta q] | same source SHA 655695d1... | IDENTICAL_CORE |
| integrator | DOP853 | DOP853 | IDENTICAL |
| optimizer | TRF, jac=3-point, scalar log(ci) | TRF, jac=3-point, (cr,ci) | DIMENSION_ADAPTED |
| fallback policy | five starts; first certified | five starts; first certified | IDENTICAL_POLICY |
| spectral domain | cr=0; 1e-12<ci<=1 | cr>=0; 1e-12<ci<=0.20 | PHYSICAL_BRANCH_ADAPTATION |
| fresh root residual | <=1e-8 | <=1e-8 | IDENTICAL_THRESHOLD |
| modal reconstruction | nominal/strict; fixed root | nominal/strict; fixed root | SAME_PRINCIPLE |
| modal mismatch | both <=1e-6 | both <1e-6 | LITERAL_INEQUALITY_DIFF |
| nominal/strict pressure | aligned rel-L2 <=1e-3 | aligned rel-L2 <1e-3 | LITERAL_INEQUALITY_DIFF |
| decay/far-field | four mu>0; amplitude <=1e-5 | four mu>0; amplitude <1e-5 | SAME_PRINCIPLE_LITERAL_DIFF |
| scientific spectral score | ci and alpha ci | cr, ci and alpha ci | DIMENSION_ADAPTED |
| scientific modal score | Ep, Op, Oq on 241 points | same thresholds and grid | HARMONIZED |
