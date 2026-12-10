# Shooting benchmark

The benchmark compares one PINN-seeded and one random-seeded start per target/configuration. Three atlas initializations and three random seeds produce 12,000 attempts. Random initial guesses are uniform in `cr` and log-uniform in positive `ci`, with deterministic per-target seeds. PINN seeds are frozen direct predictions with admissibility projection and no jitter in the final run.

PINN-seeded shooting achieves 5,854/6,000 joint successes; random shooting achieves 3,079/6,000. Thirty-eight mode reconstructions are uncertified. The multi-start extension retrospectively permutes the same three random attempts and stops at the first numerically certified mode; its six orders are not independent campaigns.
