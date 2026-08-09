"""
===========================================================
AetherVision

Module : Model Factory

Purpose
-------
Create configurable computer-vision models.

The factory keeps model construction separate from
the training pipeline.

===========================================================
"""

import torch.nn as nn
from torchvision import models

from utils.logger import get_logger


logger = get_logger(__name__)


class ModelFactory:

    @staticmethod
    def create(
        name: str,
        num_classes: int,
        pretrained: bool = True
    ):
        """
        Create a vision model.

        Parameters
        ----------
        name : str
            Model architecture name.

        num_classes : int
            Number of classes in the dataset.

        pretrained : bool
            Whether to start from pretrained weights.

        Returns
        -------
        torch.nn.Module
            Configured model.
        """

        name = name.lower()

        if num_classes <= 0:
            raise ValueError(
                "num_classes must be greater than zero."
            )

        if name == "efficientnet_b0":

            return ModelFactory._create_efficientnet_b0(
                num_classes=num_classes,
                pretrained=pretrained
            )

        raise ValueError(
            f"Unsupported model: {name}"
        )

    # --------------------------------------------------

    @staticmethod
    def _create_efficientnet_b0(
        num_classes: int,
        pretrained: bool
    ):

        if pretrained:

            weights = (
                models.EfficientNet_B0_Weights.DEFAULT
            )

        else:

            weights = None

        model = models.efficientnet_b0(
            weights=weights
        )

        input_features = (
            model.classifier[1].in_features
        )

        model.classifier[1] = nn.Linear(
            input_features,
            num_classes
        )

        logger.info(
            "Created EfficientNet-B0 "
            f"with {num_classes} output classes."
        )

        return model