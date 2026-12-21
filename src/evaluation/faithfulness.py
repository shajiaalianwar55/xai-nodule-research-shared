import numpy as np
import torch


def top_fraction_indices(
    attribution_map: np.ndarray,
    fraction: float,
) -> np.ndarray:
    """
    Return a boolean mask containing the highest-attribution
    fraction of pixels.

    Example:
        fraction=0.10 selects the top 10% of pixels.
    """

    if not 0 < fraction <= 1:
        raise ValueError(
            "fraction must be greater than 0 and at most 1."
        )

    flat = attribution_map.flatten()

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

    mask_flat = np.zeros(
        number_of_pixels,
        dtype=bool,
    )

    mask_flat[indices] = True

    return mask_flat.reshape(
        attribution_map.shape
    )


def mask_input_pixels(
    image_tensor: torch.Tensor,
    pixel_mask: np.ndarray,
    replacement_tensor: torch.Tensor,
) -> torch.Tensor:
    """
    Replace selected image pixels with values from a shared
    replacement tensor.

    image_tensor:
        [1, C, H, W]

    pixel_mask:
        [H, W] boolean array

    replacement_tensor:
        Same shape as image_tensor.
    """

    if image_tensor.shape != replacement_tensor.shape:
        raise ValueError(
            "image_tensor and replacement_tensor must have "
            "the same shape."
        )

    mask = torch.from_numpy(
        pixel_mask
    ).to(
        image_tensor.device
    )

    mask = mask.unsqueeze(
        0
    ).unsqueeze(
        0
    )

    mask = mask.expand_as(
        image_tensor
    )

    masked_image = torch.where(
        mask,
        replacement_tensor,
        image_tensor,
    )

    return masked_image


def class_probability(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    target_class: int,
) -> float:
    """
    Return the model probability for one target class.
    """

    model.eval()

    with torch.no_grad():

        logits = model(
            image_tensor
        )

        probabilities = torch.softmax(
            logits,
            dim=1,
        )

    return float(
        probabilities[
            0,
            target_class
        ].item()
    )


def confidence_drop(
    original_probability: float,
    masked_probability: float,
) -> float:
    """
    Measure how much target-class confidence falls after
    important pixels are removed.

    Larger positive values indicate a stronger drop.
    """

    return float(
        original_probability
        - masked_probability
    )

def deletion_curve(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    attribution_map: np.ndarray,
    target_class: int,
    replacement_tensor: torch.Tensor,
    fractions: list[float],
) -> list[dict]:
    """
    Measure how target-class confidence changes as increasing
    fractions of the most important pixels are removed.

    The same function will be used for Grad-CAM and
    Integrated Gradients.
    """

    original_probability = class_probability(
        model=model,
        image_tensor=image_tensor,
        target_class=target_class,
    )

    results = [
        {
            "fraction_removed": 0.0,
            "probability": original_probability,
            "confidence_drop": 0.0,
        }
    ]

    for fraction in fractions:

        pixel_mask = top_fraction_indices(
            attribution_map=attribution_map,
            fraction=fraction,
        )

        masked_image = mask_input_pixels(
            image_tensor=image_tensor,
            pixel_mask=pixel_mask,
            replacement_tensor=replacement_tensor,
        )

        masked_probability = class_probability(
            model=model,
            image_tensor=masked_image,
            target_class=target_class,
        )

        drop = confidence_drop(
            original_probability=original_probability,
            masked_probability=masked_probability,
        )

        results.append(
            {
                "fraction_removed": float(fraction),
                "probability": masked_probability,
                "confidence_drop": drop,
            }
        )

    return results