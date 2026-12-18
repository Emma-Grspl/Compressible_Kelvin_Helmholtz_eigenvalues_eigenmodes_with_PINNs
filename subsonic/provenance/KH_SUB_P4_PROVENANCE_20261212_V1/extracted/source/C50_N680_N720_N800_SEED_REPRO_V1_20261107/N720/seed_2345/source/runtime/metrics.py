from __future__ import annotations
import numpy as np
import math

def trapz(values: np.ndarray, x: np.ndarray) -> complex:
    return np.trapz(values, x)

def weighted_norm(
    values: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
) -> float:
    values = np.asarray(values, dtype=np.complex128)[mask]
    y = np.asarray(y, dtype=float)[mask]
    if len(y) < 2:
        return 0.0
    value = float(np.real(trapz(np.abs(values) ** 2, y)))
    return math.sqrt(max(value, 0.0))

def overlap_complex(
    first: np.ndarray,
    second: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
) -> float:
    first = np.asarray(first, dtype=np.complex128)[mask]
    second = np.asarray(second, dtype=np.complex128)[mask]
    y = np.asarray(y, dtype=float)[mask]

    if len(y) < 2:
        return float("nan")

    first_norm = weighted_norm(first, y, np.ones(len(y), dtype=bool))
    second_norm = weighted_norm(second, y, np.ones(len(y), dtype=bool))

    if first_norm <= 0.0 or second_norm <= 0.0:
        return 0.0

    numerator = abs(trapz(np.conjugate(first) * second, y))
    return float(numerator / (first_norm * second_norm))

def phase_alignment(
    source: np.ndarray,
    target: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
) -> complex:
    source = np.asarray(source, dtype=np.complex128)
    target = np.asarray(target, dtype=np.complex128)
    y = np.asarray(y, dtype=float)

    source_m = source[mask]
    target_m = target[mask]
    y_m = y[mask]

    denominator = trapz(np.conjugate(source_m) * source_m, y_m)
    if abs(denominator) <= 1.0e-30:
        return 1.0 + 0.0j
    return complex(trapz(np.conjugate(source_m) * target_m, y_m) / denominator)

def rel_l2(
    prediction: np.ndarray,
    reference: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
) -> float:
    prediction = np.asarray(prediction, dtype=np.complex128)[mask]
    reference = np.asarray(reference, dtype=np.complex128)[mask]
    y = np.asarray(y, dtype=float)[mask]

    numerator = float(
        np.real(trapz(np.abs(prediction - reference) ** 2, y))
    )
    denominator = float(
        np.real(trapz(np.abs(reference) ** 2, y))
    )
    if denominator <= 0.0:
        return float("nan")
    return math.sqrt(max(numerator, 0.0) / denominator)

def fields_from_pq(
    y: np.ndarray,
    p: np.ndarray,
    q: np.ndarray,
    alpha: float,
    mach: float,
    ci: float,
) -> dict[str, np.ndarray]:
    c = 1j * float(ci)
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=np.complex128)
    q = np.asarray(q, dtype=np.complex128)
    u_bar = np.tanh(y)
    du_bar = 1.0 - u_bar**2
    denom = u_bar - c

    rho = float(mach) ** 2 * p
    v = -q / (1j * float(alpha) * denom)
    u = -(du_bar * v + 1j * float(alpha) * p) / (
        1j * float(alpha) * denom
    )
    gamma = q / np.where(
        np.abs(p) > 1.0e-14,
        p,
        np.nan + 1j * np.nan,
    )
    return {
        "p": p,
        "q": q,
        "rho": rho,
        "u": u,
        "v": v,
        "gamma": gamma,
    }

def modal_mask(
    y: np.ndarray,
    p_reference: np.ndarray,
    *,
    y_max: float,
    amplitude_floor: float,
) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    p_reference = np.asarray(p_reference, dtype=np.complex128)
    mask = np.abs(y) <= float(y_max)

    finite = np.abs(p_reference[np.isfinite(p_reference)])
    if finite.size:
        mask &= (
            np.abs(p_reference)
            >= float(amplitude_floor) * float(np.max(finite))
        )

    if int(np.count_nonzero(mask)) < 20:
        mask = np.abs(y) <= float(y_max)
    if int(np.count_nonzero(mask)) < 20:
        mask = np.isfinite(y)
    return mask
