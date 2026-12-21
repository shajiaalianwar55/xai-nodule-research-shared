import numpy as np


def pointing_game(
    attribution_map: np.ndarray,
    expert_mask: np.ndarray,
) -> int:
    """
    Return 1 if the strongest attribution pixel lies
    inside the expert mask, otherwise return 0.
    """

    max_index = np.unravel_index(
        np.argmax(attribution_map),
        attribution_map.shape,
    )

    return int(
        bool(expert_mask[max_index])
    )


def threshold_map(
    attribution_map: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """
    Convert a normalized attribution map into a
    binary explanation mask.
    """

    return attribution_map >= threshold


def iou_score(
    predicted_mask: np.ndarray,
    expert_mask: np.ndarray,
) -> float:
    """
    Intersection over Union.
    """

    predicted_mask = predicted_mask.astype(bool)
    expert_mask = expert_mask.astype(bool)

    intersection = np.logical_and(
        predicted_mask,
        expert_mask,
    ).sum()

    union = np.logical_or(
        predicted_mask,
        expert_mask,
    ).sum()

    if union == 0:
        return 0.0

    return float(
        intersection / union
    )


def dice_score(
    predicted_mask: np.ndarray,
    expert_mask: np.ndarray,
) -> float:
    """
    Dice coefficient.
    """

    predicted_mask = predicted_mask.astype(bool)
    expert_mask = expert_mask.astype(bool)

    intersection = np.logical_and(
        predicted_mask,
        expert_mask,
    ).sum()

    denominator = (
        predicted_mask.sum()
        + expert_mask.sum()
    )

    if denominator == 0:
        return 0.0

    return float(
        (2 * intersection) / denominator
    )

def top_fraction_mask(
    attribution_map: np.ndarray,
    fraction: float,
) -> np.ndarray:
    """
    Keep exactly the highest-attribution fraction of pixels.

    Example:
        fraction=0.025 keeps the top 2.5% of pixels.

    The same rule is used for Grad-CAM and
    Integrated Gradients.
    """

    if not 0 < fraction <= 1:
        raise ValueError(
            "fraction must be greater than 0 and at most 1."
        )

    flat = attribution_map.flatten()

    if np.max(flat) <= 0:
        return np.zeros_like(
            attribution_map,
            dtype=bool,
        )

    number_of_pixels = flat.size

    k = max(
        1,
        int(
            np.ceil(
                fraction * number_of_pixels
            )
        ),
    )

    indices = np.argsort(
        -flat,
        kind="stable",
    )[:k]

    binary_flat = np.zeros(
        number_of_pixels,
        dtype=bool,
    )

    binary_flat[indices] = True

    return binary_flat.reshape(
        attribution_map.shape
    )