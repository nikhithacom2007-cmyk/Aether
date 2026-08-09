"""
===========================================================
AetherVision

Module : Image Transforms

Purpose
-------
Convert raw images into tensors suitable for
computer vision models.

Training and validation/test pipelines are kept
separate because training can use random augmentation,
while evaluation should remain deterministic.

===========================================================
"""

from torchvision import transforms


class ImageTransforms:
    """
    Factory for AetherVision image transformation pipelines.
    """

    IMAGE_SIZE = 224

    # ImageNet statistics used by common pretrained
    # ImageNet models.
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]

    @classmethod
    def training(cls):
        """
        Transform pipeline used during model training.
        """

        return transforms.Compose([
            transforms.Resize(
                (cls.IMAGE_SIZE, cls.IMAGE_SIZE)
            ),

            transforms.RandomHorizontalFlip(
                p=0.5
            ),

            transforms.RandomRotation(
                degrees=10
            ),

            transforms.ToTensor(),

            transforms.Normalize(
                mean=cls.IMAGENET_MEAN,
                std=cls.IMAGENET_STD
            )
        ])

    @classmethod
    def validation(cls):
        """
        Transform pipeline used during validation.
        """

        return transforms.Compose([
            transforms.Resize(
                (cls.IMAGE_SIZE, cls.IMAGE_SIZE)
            ),

            transforms.ToTensor(),

            transforms.Normalize(
                mean=cls.IMAGENET_MEAN,
                std=cls.IMAGENET_STD
            )
        ])

    @classmethod
    def test(cls):
        """
        Transform pipeline used during testing.
        """

        return transforms.Compose([
            transforms.Resize(
                (cls.IMAGE_SIZE, cls.IMAGE_SIZE)
            ),

            transforms.ToTensor(),

            transforms.Normalize(
                mean=cls.IMAGENET_MEAN,
                std=cls.IMAGENET_STD
            )
        ])