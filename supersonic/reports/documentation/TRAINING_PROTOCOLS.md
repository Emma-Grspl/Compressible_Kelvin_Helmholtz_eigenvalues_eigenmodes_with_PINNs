# Training protocols

Training combines spectral supervision, modal supervision, Riccati physics, boundary terms, and compatibility losses with per-configuration weights. Trainers use Adam stages for spectrum, frozen-spectrum modal training, and joint optimization; exact stage parameters are stored in each `TRAINING_PIPELINE.json` where recovered.

REFERENCE experts have campaign-specific seeds and selection histories. SEED_2345 and SEED_3456 use the same parent configuration and initial checkpoint geometry with their named retraining seeds. PINN_02 and PINN_16 lack certified original command evidence; their manifests record an author-approved standard schedule (`[2000,4000,4000]` steps and stated learning rates). This must not be described as recovered historical fact.
