"""Dependency-light tests for shared robustness metrics."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.robustness import perturb_grayscale, attribution_stability


def main():
    a = np.arange(16, dtype=float).reshape(4, 4) / 15
    same = attribution_stability(a, a, 0.25)
    assert np.isclose(same["pearson"], 1)
    assert np.isclose(same["top_fraction_iou"], 1)
    reversed_map = attribution_stability(a, 1 - a, 0.25)
    assert np.isclose(reversed_map["pearson"], -1)
    assert reversed_map["top_fraction_iou"] == 0
    flat = attribution_stability(a, np.zeros_like(a))
    assert flat["degenerate_map"] and np.isnan(flat["pearson"])
    noise1 = perturb_grayscale(a, "gaussian_noise_0.01", 42)
    noise2 = perturb_grayscale(a, "gaussian_noise_0.01", 42)
    assert np.array_equal(noise1, noise2)
    assert noise1.min() >= 0 and noise1.max() <= 1
    assert np.allclose(perturb_grayscale(a, "brightness_plus_0.05", 42),
                       np.clip(a + 0.05, 0, 1))
    assert np.allclose(perturb_grayscale(a, "brightness_minus_0.05", 42),
                       np.clip(a - 0.05, 0, 1))
    print("[PASS] Robustness metrics and perturbations")


if __name__ == "__main__":
    main()
