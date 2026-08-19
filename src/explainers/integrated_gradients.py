import time
from typing import Any, Dict

import torch

from src.explainers.base_explainer import BaseExplainer


class IntegratedGradientsExplainer(BaseExplainer):
    """
    Integrated Gradients explainer for the frozen ResNet18 classifier.

    This initial implementation keeps the baseline and number of
    integration steps configurable so they can later be tested on
    validation images before the final configuration is frozen.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        steps: int = 50,
    ):
        super().__init__(model)
        self.steps = steps

    def explain(
        self,
        input_tensor: torch.Tensor,
        target_class: int,
        baseline: torch.Tensor | None = None,
    ) -> Dict[str, Any]:

        start_time = time.perf_counter()

        # Default baseline is an all-zero tensor.
        # We will later compare baseline choices on validation data.
        if baseline is None:
            baseline = torch.zeros_like(input_tensor)

        # Create points between baseline and real image.
        alphas = torch.linspace(
            0.0,
            1.0,
            steps=self.steps,
            device=input_tensor.device,
        )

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
        # into a single 2D attribution map.
        raw_map = attribution.sum(
            dim=1
        ).squeeze(0)

        # Absolute magnitude for the initial visualization map.
        standardized_map = raw_map.abs()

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
                "baseline": "zero",
            },
            "runtime_seconds": runtime,
        }