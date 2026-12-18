# PINN_02 active configuration audit

## Conclusion

PINN_02 is not a kappa/q/log-amplitude model. Its selected candidate P02_DIRECT_P_SCALED predicts complex pressure and a scaled derivative representation, and its forward method returns physical complex pressure and physical dp/dy. Several keys in resolved_config.json are inherited metadata or Riccati-era fields and are not consumed by the true direct implementation.

## Frozen sources

- 02_PIPELINES/REFERENCE/PINN_02/resolved_config.json — SHA-256 00d9ebfac000d4970cf0f485473a6423c5beaa963a307234eed731d74fe1ff86.
- 02_PIPELINES/REFERENCE/PINN_02/trainer.py — SHA-256 c0c3da340b669ec989b9035ac3b2c2bf54dd59f244d789a37169d6de599c4f04.
- kh_direct_model_v1.py in shared object f98d... — SHA-256 f98d134c0f81494ddd7ecef06f13cc2047221dbe9157183d60373943f9ad0049.
- kh_direct_training_v1.py in shared object 7b7a... — SHA-256 7b7aaf5e3591a95c958c265fa93f7b3a805da88ec1bb4e16e7e60bf436a08c27.
- kh_direct_s8_v1.py — SHA-256 e5bafa538ec495cd469977ef345e1ee4f159c6bcdfd56dd5591281d188a4f576.

## Active model fields

The trainer build_model function passes these values into KHSupersonicDirectPINN and they affect construction or normalization:

- modal_representation = p_scaled;
- alpha_min, alpha_max, mach_min, mach_max;
- model.xi_max and model.mapping_scale;
- model.spectral_width and model.spectral_depth;
- model.modal_width and model.modal_depth;
- model.n_frequencies and model.mode_experts;
- model.cr_min, model.cr_max, model.ci_floor, model.ci_max.

Under p_scaled, the two raw derivative channels represent Q = (dp/dy)/alpha; forward multiplies them by alpha and returns physical dp/dy. Pressure is center-gauged to p(xi=0)=1+0i.

## Active supervision and loss fields

- dataset_file selects the training frame.
- modal_reference_index selects complete modal targets.
- use_modal_supervision is an enforced guard.
- n_modal_anchors and n_spectral_anchors are enforced against the selected complete-anchor count.
- direct_loss_weights are active:
  - ode_real, ode_imag;
  - compatibility;
  - boundary_real, boundary_imag;
  - modal_pressure, modal_gradient;
  - spectral.
- seed and output_dir are active runtime controls.
- mach_split and usable_as_training_anchor columns in the dataset, rather than split_policy metadata, determine the actual training subset.
- alpha/Mach bounds are active for physics sampling and network normalization.

## Inherited or descriptive fields not active in this implementation

- loss_weights is copied into a local dictionary but kh_direct_training_v1.compute_losses reads direct_loss_weights, not loss_weights. The Riccati keys boundary_kappa, boundary_q, log_amp_compatibility, modal_kappa, modal_log_amp, modal_q, riccati_kappa, and riccati_q must not be presented as PINN_02 active loss terms.
- model.alpha_split and model.alpha_gate_width are present in the JSON but are not passed by trainer.build_model to the direct constructor. They are inactive for this selected implementation.
- comparison_policy and coordinate_policy are descriptive metadata.
- split_policy is descriptive here; the loaded dataset's mach_split column controls selection.
- use_spectral_supervision is present, but this trainer does not branch on it: spectral targets and the joint-stage spectral term are used directly. It should not be described as a runtime switch.
- n_spectral_anchors and n_modal_anchors validate completeness; they do not themselves choose which anchors are loaded.

## Article reporting rule

F02/T01 should report the direct pressure ODE, compatibility, complex far-field boundary conditions, spectral supervision, complex pressure supervision, and physical-gradient supervision. They should add a footnote that historical Riccati fields remain in the resolved configuration for provenance but are inactive. F04 must decode PINN_02 as direct p and p-prime channels, not through kappa/q/log-amplitude reconstruction.

