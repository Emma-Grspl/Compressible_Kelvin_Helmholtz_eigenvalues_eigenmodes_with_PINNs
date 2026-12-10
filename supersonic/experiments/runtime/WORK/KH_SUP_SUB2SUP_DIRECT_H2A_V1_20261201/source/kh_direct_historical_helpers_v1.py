"""AST-exact copies of the SHA-pinned archived spectral loss and physics sampler.
"""
from __future__ import annotations
import torch
from src.physics.kh_supersonic_riccati_residual import y_to_xi

def spectral_loss(
    model: KHSupersonicLocalPINN,
    targets: dict[str, torch.Tensor],
) -> torch.Tensor:
    cr_prediction, ci_prediction = (
        model.get_spectrum(targets["alpha"])
    )

    loss_cr = (
        (
            cr_prediction - targets["cr"]
        )
        / targets["cr_scale"]
    ).square().mean()

    loss_ci = (
        (
            ci_prediction - targets["ci"]
        )
        / targets["ci_scale"]
    ).square().mean()

    epsilon = 1.0e-6

    loss_log_ci = (
        torch.log(ci_prediction + epsilon)
        - torch.log(targets["ci"] + epsilon)
    ).square().mean()

    return (
        loss_cr
        + loss_ci
        + 0.25 * loss_log_ci
    )

def sample_interior(
    model: KHSupersonicLocalPINN,
    *,
    n_points: int,
    alpha_min: float,
    alpha_max: float,
    xi_max: float,
    generator: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_global = int(round(0.40 * n_points))
    n_center = int(round(0.25 * n_points))
    n_critical = int(round(0.25 * n_points))

    n_tail = (
        n_points
        - n_global
        - n_center
        - n_critical
    )

    def random_alpha(count: int) -> torch.Tensor:
        return (
            alpha_min
            + (alpha_max - alpha_min)
            * torch.rand(
                count,
                1,
                generator=generator,
                device=device,
            )
        )

    alpha_global = random_alpha(n_global)

    xi_global = (
        -xi_max
        + 2.0 * xi_max
        * torch.rand(
            n_global,
            1,
            generator=generator,
            device=device,
        )
    )

    alpha_center = random_alpha(n_center)

    y_center = (
        1.5
        * torch.randn(
            n_center,
            1,
            generator=generator,
            device=device,
        )
    )

    xi_center = y_to_xi(
        y_center,
        model.get_mapping_scale(),
    )

    alpha_critical = random_alpha(
        n_critical
    )

    with torch.no_grad():
        cr_critical = model.get_cr(
            alpha_critical
        )

        y_critical_center = torch.atanh(
            cr_critical.clamp(
                min=-0.98,
                max=0.98,
            )
        )

    y_critical = (
        y_critical_center
        + 0.75
        * torch.randn(
            n_critical,
            1,
            generator=generator,
            device=device,
        )
    )

    xi_critical = y_to_xi(
        y_critical,
        model.get_mapping_scale(),
    )

    alpha_tail = random_alpha(n_tail)

    tail_sign = torch.where(
        torch.rand(
            n_tail,
            1,
            generator=generator,
            device=device,
        ) < 0.5,
        -torch.ones(
            n_tail,
            1,
            device=device,
        ),
        torch.ones(
            n_tail,
            1,
            device=device,
        ),
    )

    xi_tail = (
        tail_sign
        * (
            0.80 * xi_max
            + 0.20 * xi_max
            * torch.rand(
                n_tail,
                1,
                generator=generator,
                device=device,
            )
        )
    )

    xi = torch.cat(
        [
            xi_global,
            xi_center,
            xi_critical,
            xi_tail,
        ],
        dim=0,
    ).clamp(
        min=-xi_max,
        max=xi_max,
    )

    alpha = torch.cat(
        [
            alpha_global,
            alpha_center,
            alpha_critical,
            alpha_tail,
        ],
        dim=0,
    )

    xi.requires_grad_(True)

    return xi, alpha
