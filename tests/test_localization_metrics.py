import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


from src.evaluation.localization import (
    pointing_game,
    threshold_map,
    iou_score,
    dice_score,
    top_fraction_mask,
)


print("\n=== LOCALIZATION METRICS TEST ===")


# --------------------------------------------------
# TOY EXPERT MASK
# --------------------------------------------------

expert_mask = np.array([
    [0, 0, 0, 0],
    [0, 1, 1, 0],
    [0, 1, 1, 0],
    [0, 0, 0, 0],
], dtype=bool)


# --------------------------------------------------
# TOY ATTRIBUTION MAP
# Strongest value lies inside expert mask.
# --------------------------------------------------

attribution_map = np.array([
    [0.1, 0.1, 0.1, 0.1],
    [0.1, 0.9, 0.8, 0.1],
    [0.1, 0.7, 0.6, 0.1],
    [0.1, 0.1, 0.1, 0.1],
])


# --------------------------------------------------
# POINTING GAME
# --------------------------------------------------

pointing_result = pointing_game(
    attribution_map,
    expert_mask,
)

print(
    "Pointing Game:",
    pointing_result,
)

assert pointing_result == 1


# --------------------------------------------------
# THRESHOLD
# --------------------------------------------------

predicted_mask = threshold_map(
    attribution_map,
    threshold=0.5,
)

print("\nPredicted mask:")
print(predicted_mask.astype(int))


# This threshold should recover the expert region exactly.
assert np.array_equal(
    predicted_mask,
    expert_mask,
)


# --------------------------------------------------
# IOU
# --------------------------------------------------

iou = iou_score(
    predicted_mask,
    expert_mask,
)

print(
    "\nIoU:",
    iou,
)

assert np.isclose(
    iou,
    1.0,
)


# --------------------------------------------------
# DICE
# --------------------------------------------------

dice = dice_score(
    predicted_mask,
    expert_mask,
)

print(
    "Dice:",
    dice,
)

assert np.isclose(
    dice,
    1.0,
)

# --------------------------------------------------
# TOP-FRACTION MASK
# --------------------------------------------------

top_fraction_attribution = np.array([
    [0.1, 0.2],
    [0.9, 0.8],
])

top_mask = top_fraction_mask(
    top_fraction_attribution,
    fraction=0.5,
)

expected_top_mask = np.array([
    [0, 0],
    [1, 1],
], dtype=bool)

print("\nTop-fraction mask:")
print(top_mask.astype(int))

assert np.array_equal(
    top_mask,
    expected_top_mask,
)

print(
    "\n[PASS] Shared localization metrics work correctly."
)