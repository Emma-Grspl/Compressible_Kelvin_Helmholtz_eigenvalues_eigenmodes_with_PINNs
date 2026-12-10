# PINN architectures

Each resolved configuration separates a spectral network from a modal network. Recorded fields include spectral/modal depth and width, Fourier-frequency count, modal expert count, phase-speed bounds, coordinate mapping scale, and modal-domain limit. Inputs are `(Mach, alpha)` for the spectral branch; the modal branch additionally evaluates the transformed transverse coordinate.

Modal supervision uses `kappa`, `q`, and centered `log|p/p(0)|` on 128 fixed points per anchor within `|y|<=40`. The direct modal loader enforces that spectral training anchors and modal targets share identical coordinates. Architecture values vary by expert and must be cited from the model registry/configuration rather than generalized from one example.
