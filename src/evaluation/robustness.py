"""Shared attribution stability metrics and intensity perturbations."""

import numpy as np

from src.evaluation.localization import top_fraction_mask, iou_score


def perturb_grayscale(pixels, perturbation, seed):
    """Perturb unnormalized grayscale intensity in [0, 1], preserving shape."""
    pixels = np.asarray(pixels, dtype=np.float32)
    if pixels.ndim != 2 or not np.isfinite(pixels).all():
        raise ValueError("Expected a finite 2-D grayscale image.")
    if pixels.min() < 0 or pixels.max() > 1:
        raise ValueError("Expected intensities in [0, 1].")

    if perturbation == "gaussian_noise_0.01":
        rng = np.random.default_rng(seed)
        changed = pixels + rng.normal(0, 0.01, pixels.shape)
    elif perturbation == "brightness_plus_0.05":
        changed = pixels + 0.05
    elif perturbation == "brightness_minus_0.05":
        changed = pixels - 0.05
    else:
        raise ValueError(f"Unknown perturbation: {perturbation}")

    return np.clip(changed, 0, 1).astype(np.float32)


def attribution_stability(original, perturbed, fraction=0.025):
    """Compare two aligned nonnegative standardized attribution maps.

    Constant maps are flagged rather than assigned artificial correlation
    or top-pixel overlap scores. NaN values are retained in CSV outputs.
    """
    a = np.asarray(original, dtype=np.float64)
    b = np.asarray(perturbed, dtype=np.float64)
    if a.ndim != 2 or a.shape != b.shape:
        raise ValueError("Expected equally shaped 2-D attribution maps.")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Attribution maps must be finite.")

    if np.ptp(a) <= 1e-12 or np.ptp(b) <= 1e-12:
        return {
            "pearson": np.nan,
            "top_fraction_iou": np.nan,
            "degenerate_map": True,
        }

    return {
        "pearson": float(np.corrcoef(a.ravel(), b.ravel())[0, 1]),
        "top_fraction_iou": iou_score(
            top_fraction_mask(a, fraction),
            top_fraction_mask(b, fraction),
        ),
        "degenerate_map": False,
    }
