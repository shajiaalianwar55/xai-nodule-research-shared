"""
Minimal reusable Grad-CAM core for the frozen ResNet18 classifier.

Independent of data loading, target-layer selection, target-class policy,
localization metrics, and experiment orchestration.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _normalize_cam_safely(
    cam: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    cam_min = cam.min()
    cam_max = cam.max()

    if (cam_max - cam_min) < eps:
        return torch.zeros_like(cam)

    return (cam - cam_min) / (cam_max - cam_min)


def compute_gradcam(
    model: nn.Module,
    image_tensor: torch.Tensor,
    target_class: int,
    target_layer: nn.Module,
    *,
    resize_to_input: bool = False,
) -> dict:
    """
    Compute Grad-CAM for one preprocessed image.

    Parameters
    ----------
    model:
        Already-constructed frozen classifier.

    image_tensor:
        Preprocessed tensor shaped [C, H, W] or [1, C, H, W].

    target_class:
        Class index c used for the target score y^c.

    target_layer:
        Explicit convolutional module whose activations are explained.

    resize_to_input:
        If True, bilinearly resize ``normalized_cam`` to the input
        spatial size and return it under ``resized_cam``.

    Returns
    -------
    dict with:
        raw_cam:
            Native-resolution ReLU CAM at feature-map spatial size.
        normalized_cam:
            Native-resolution min-max normalized visualization CAM.
        resized_cam:
            Present when ``resize_to_input=True``. The normalized CAM
            resized to the input spatial resolution.
    """

    if image_tensor.dim() == 3:
        image_tensor = image_tensor.unsqueeze(0)
    elif image_tensor.dim() != 4:
        raise ValueError(
            "image_tensor must have shape [C, H, W] or [1, C, H, W]."
        )

    if image_tensor.shape[0] != 1:
        raise ValueError(
            "Grad-CAM core supports batch size 1."
        )

    device = next(model.parameters()).device
    image_tensor = image_tensor.to(device)

    activations: dict[str, torch.Tensor] = {}
    gradients: dict[str, torch.Tensor] = {}

    def forward_hook(
        _module: nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        activations["A"] = output

    def backward_hook(
        _module: nn.Module,
        _grad_input: tuple[torch.Tensor, ...],
        grad_output: tuple[torch.Tensor, ...],
    ) -> None:
        gradients["dA"] = grad_output[0]

    forward_handle = target_layer.register_forward_hook(
        forward_hook
    )
    backward_handle = target_layer.register_full_backward_hook(
        backward_hook
    )

    model.eval()

    try:
        model.zero_grad(set_to_none=True)

        with torch.enable_grad():
            logits = model(image_tensor)
            target_score = logits[0, target_class]
            target_score.backward()

        if "A" not in activations:
            raise RuntimeError(
                "Failed to capture target-layer activations."
            )

        if "dA" not in gradients:
            raise RuntimeError(
                "Failed to capture target-layer gradients."
            )

        feature_maps = activations["A"]
        feature_gradients = gradients["dA"]

        if feature_maps.dim() != 4:
            raise RuntimeError(
                "Grad-CAM requires a 4-D spatial feature map "
                f"[B, C, H, W] for activations, but got shape "
                f"{tuple(feature_maps.shape)}."
            )

        if feature_gradients.dim() != 4:
            raise RuntimeError(
                "Grad-CAM requires a 4-D spatial feature map "
                f"[B, C, H, W] for gradients, but got shape "
                f"{tuple(feature_gradients.shape)}."
            )

        # alpha_k = mean over spatial dimensions of d(y^c) / d(A^k)
        channel_weights = feature_gradients.mean(
            dim=(2, 3),
            keepdim=True,
        )

        # CAM = ReLU(sum_k alpha_k * A^k)
        cam = (channel_weights * feature_maps).sum(dim=1)
        cam = F.relu(cam)

        raw_cam = cam.detach().squeeze(0)
        normalized_cam = _normalize_cam_safely(raw_cam)

        result = {
            "raw_cam": raw_cam,
            "normalized_cam": normalized_cam,
            "target_class": target_class,
            "target_score": float(
                target_score.detach().cpu()
            ),
            "raw_cam_shape": tuple(raw_cam.shape),
        }

        if resize_to_input:
            input_height, input_width = image_tensor.shape[-2:]
            resized_cam = F.interpolate(
                normalized_cam.unsqueeze(0).unsqueeze(0),
                size=(input_height, input_width),
                mode="bilinear",
                align_corners=False,
            ).squeeze().detach()

            result["resized_cam"] = resized_cam
            result["resized_cam_shape"] = tuple(
                resized_cam.shape
            )

        return result

    finally:
        forward_handle.remove()
        backward_handle.remove()
