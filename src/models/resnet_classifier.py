import torch.nn as nn
from torchvision.models import (
    resnet18,
    ResNet18_Weights,
)


def create_resnet18_classifier(
    num_classes=2,
    pretrained=True,
):
    """
    Create the shared ResNet18 classifier.

    Classes:
        0 = no nodule
        1 = nodule present
    """

    # ---------------------------------------------
    # LOAD RESNET18
    # ---------------------------------------------

    if pretrained:
        weights = ResNet18_Weights.DEFAULT
    else:
        weights = None

    model = resnet18(
        weights=weights
    )


    # ---------------------------------------------
    # REPLACE FINAL CLASSIFICATION LAYER
    # ---------------------------------------------

    input_features = model.fc.in_features

    model.fc = nn.Linear(
        input_features,
        num_classes
    )


    return model