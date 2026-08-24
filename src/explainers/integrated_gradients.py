import time
from typing import Any, Dict

import torch

from src.explainers.base_explainer import BaseExplainer


class IntegratedGradientsExplainer(BaseExplainer):
    """
    Integrated Gradients explainer for the frozen ResNet18 classifier.

    The number of integration steps and baseline remain configurable
    so that the same implementation can be used with the frozen
    experimental settings.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        steps: int = 100,
    ):
        super().__init__(model)
        self.steps = steps

    def explain(
        self,
        input_tensor: torch.Tensor,
        target_class: int,
        baseline: torch.Tensor | None = None,
        baseline_name: str = "zero",
    ) -> Dict[str, Any]:

        start_time = time.perf_counter()

        # Use a zero tensor only when no baseline is provided.
        if baseline is None:
            baseline = torch.zeros_like(input_tensor)
            baseline_name = "normalized_zero"

        # Right Riemann approximation:
        # evaluate gradients at 1/m, 2/m, ..., m/m.
        alphas = torch.arange(
            1,
            self.steps + 1,
            device=input_tensor.device,
            dtype=input_tensor.dtype,
        ) / self.steps

        gradients = []

        for alpha in alphas:
            interpolated = (
                baseline
                + alpha * (input_tensor - baseline)
            )

            interpolated = (
                interpolated.clone()
                .detach()
                .requires_grad_(True)
            )

            self.model.zero_grad()

            output = self.model(interpolated)

            target_score = output[:, target_class].sum()

            target_score.backward()

            gradients.append(
                interpolated.grad.detach()
            )

        # Average gradients along the path.
        average_gradient = torch.stack(
            gradients,
            dim=0,
        ).mean(dim=0)

        # Integrated Gradients attribution.
        attribution = (
            input_tensor - baseline
        ) * average_gradient

        # Combine the three repeated grayscale channels
        # into one 2D attribution map.
        raw_map = attribution.sum(
            dim=1
        ).squeeze(0)

        # Keep only attribution supporting the target class.
        standardized_map = torch.clamp(
            raw_map,
            min=0,
        )

        # Normalize to [0, 1].
        max_value = standardized_map.max()

        if max_value > 0:
            standardized_map = (
                standardized_map / max_value
            )

        runtime = time.perf_counter() - start_time

        return {
            "raw_map": raw_map.detach().cpu(),
            "standardized_map":
                standardized_map.detach().cpu(),
            "metadata": {
                "method": "integrated_gradients",
                "steps": self.steps,
                "target_class": target_class,
                "baseline": baseline_name,
                "sign_rule": "positive_only",
                "channel_aggregation": "sum",
            },
            "runtime_seconds": runtime,
        }