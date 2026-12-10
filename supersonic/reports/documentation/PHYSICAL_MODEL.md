# Physical model

The transferred classical sources use the normalized base velocity `u(y)=tanh(y)` and phase speed `c=cr+i ci`. The pressure equation is represented through the logarithmic derivative `gamma=p'/p=kappa+i q`. With `P=-2u'/(u-c)` and `R=1-Mach^2(u-c)^2`, the implemented Riccati system is

`kappa'=-kappa^2+q^2-Re(P)kappa+Im(P)q+alpha^2 Re(R)`

and

`q'=-2kappa q-Im(P)kappa-Re(P)q+alpha^2 Im(R)`.

The pressure modulus satisfies `|p|'=kappa|p|`. Left and right asymptotic conditions select the square-root sign of `alpha*sqrt(1-Mach^2(u_inf-c)^2)` so that the mode decays away from the shear layer. This description is extracted from `07_SHOOTING_BENCHMARK/PIPELINE/test_kappa_q_modulus_reconstruction.py`; dimensional units are not asserted by the transferred sources.
