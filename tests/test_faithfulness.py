import sys
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


from src.evaluation.faithfulness import (
    top_fraction_indices,
    mask_input_pixels,
    confidence_drop,
)

from src.evaluation.faithfulness import (
    top_fraction_indices,
    mask_input_pixels,
    confidence_drop,
    deletion_curve,
)


print("\n=== FAITHFULNESS FUNCTIONS TEST ===")


# --------------------------------------------------
# TEST TOP-FRACTION SELECTION
# --------------------------------------------------

attribution = np.array([
    [0.1, 0.8],
    [0.9, 0.2],
])

mask = top_fraction_indices(
    attribution,
    fraction=0.5,
)

expected_mask = np.array([
    [0, 1],
    [1, 0],
], dtype=bool)

print("\nTop 50% mask:")
print(mask.astype(int))

assert np.array_equal(
    mask,
    expected_mask,
)


# --------------------------------------------------
# TEST PIXEL REPLACEMENT
# --------------------------------------------------

image = torch.tensor(
    [[[
        [1.0, 2.0],
        [3.0, 4.0],
    ]]]
)

replacement = torch.zeros_like(
    image
)

masked = mask_input_pixels(
    image_tensor=image,
    pixel_mask=mask,
    replacement_tensor=replacement,
)

expected_masked = torch.tensor(
    [[[
        [1.0, 0.0],
        [0.0, 4.0],
    ]]]
)

print("\nMasked image:")
print(masked)

assert torch.equal(
    masked,
    expected_masked,
)


# --------------------------------------------------
# TEST CONFIDENCE DROP
# --------------------------------------------------

drop = confidence_drop(
    original_probability=0.90,
    masked_probability=0.55,
)

print(
    "\nConfidence drop:",
    drop,
)

assert np.isclose(
    drop,
    0.35,
)

# --------------------------------------------------
# TEST DELETION CURVE
# --------------------------------------------------

class ToyModel(torch.nn.Module):
    def forward(self, x):
        score = x.sum(dim=(1, 2, 3))

        return torch.stack(
            [
                -score,
                score,
            ],
            dim=1,
        )


toy_model = ToyModel()

toy_image = torch.tensor(
    [[[
        [1.0, 2.0],
        [3.0, 4.0],
    ]]]
)

toy_replacement = torch.zeros_like(
    toy_image
)

toy_attribution = np.array([
    [0.1, 0.8],
    [0.9, 0.2],
])

curve = deletion_curve(
    model=toy_model,
    image_tensor=toy_image,
    attribution_map=toy_attribution,
    target_class=1,
    replacement_tensor=toy_replacement,
    fractions=[0.25, 0.50],
)

print("\nDeletion curve:")

for point in curve:
    print(point)

assert len(curve) == 3

assert curve[0]["fraction_removed"] == 0.0
assert curve[1]["fraction_removed"] == 0.25
assert curve[2]["fraction_removed"] == 0.50

# Removing important pixels should not increase
# the target-class probability in this toy example.
assert (
    curve[1]["probability"]
    <= curve[0]["probability"]
)

assert (
    curve[2]["probability"]
    <= curve[1]["probability"]
)

print(
    "\n[PASS] Shared faithfulness functions work correctly."
)