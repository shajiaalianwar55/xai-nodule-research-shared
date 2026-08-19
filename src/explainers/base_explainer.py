from abc import ABC, abstractmethod
from typing import Any, Dict

import torch


class BaseExplainer(ABC):
    """
    Shared interface for all explanation methods.

    Both Integrated Gradients and Grad-CAM should follow
    this interface so the evaluation pipeline can treat
    them consistently.
    """

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.model.eval()

    @abstractmethod
    def explain(
        self,
        input_tensor: torch.Tensor,
        target_class: int,
    ) -> Dict[str, Any]:
        """
        Generate an explanation for one input.

        Expected return dictionary:

        {
            "raw_map": ...,
            "standardized_map": ...,
            "metadata": {...},
            "runtime_seconds": ...
        }
        """
        raise NotImplementedError