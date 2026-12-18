# Common modal mask audit

The frozen scientific rule uses 241 equispaced points on `[-12,12]`, `|p_ref| >= 0.02 max|p_ref|`, at least 32 points, one complex pressure alignment factor, and thresholds `E_p<=0.35`, `O_p>=0.90`, `O_q>=0.80`. The subsonic shooting closeout and both supersonic paths normalize the cutoff by the native reference maximum. The final subsonic direct loader uses the interpolated common-grid maximum. This residual definition difference cannot be recomputed casewise because the 18,000 direct profiles were not archived.

Nevertheless, all 18,000 direct classifications were rescored on the common grid with zero changes, and the 24,000 shooting closeout records zero changes among initially scorable cases. The 10,257 initially unscorable cases reflected limited reference support, not shooting failures. Fixed-root reference extension scored all of them without changing any prior classification. Of 24,000 attempts, 1,419 have no certified root; 22,581 roots/modes are available; 22,571 pass jointly (12,314 immediate plus 10,257 extended), leaving 10 spectral scientific failures.

**Status:** frozen classifications verified; literal maximum-convention identity only partially verified.
