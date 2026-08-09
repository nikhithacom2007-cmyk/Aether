"""
===========================================================
AetherVision

Module : DataLoader Factory

Purpose
-------
Create PyTorch DataLoaders for train, validation and test
datasets.

===========================================================
"""

from torch.utils.data import DataLoader

from preprocessing.dataset_loader import ImageDataset
from preprocessing.transforms import ImageTransforms
from utils.logger import get_logger


logger = get_logger(__name__)


class DataLoaderFactory:

    def __init__(
        self,
        root_path="datasets/processed",
        batch_size=32,
        num_workers=0
    ):

        self.root_path = root_path
        self.batch_size = batch_size
        self.num_workers = num_workers

    # --------------------------------------------------

    def create_train_loader(self):

        dataset = ImageDataset(
            dataset_path=self.root_path,
            split="train",
            transform=ImageTransforms.training()
        )

        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers
        )

        logger.info(
            f"Train DataLoader created: "
            f"{len(dataset)} images, "
            f"batch size {self.batch_size}"
        )

        return loader

    # --------------------------------------------------

    def create_validation_loader(self):

        dataset = ImageDataset(
            dataset_path=self.root_path,
            split="validation",
            transform=ImageTransforms.validation()
        )

        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers
        )

        logger.info(
            f"Validation DataLoader created: "
            f"{len(dataset)} images"
        )

        return loader

    # --------------------------------------------------

    def create_test_loader(self):

        dataset = ImageDataset(
            dataset_path=self.root_path,
            split="test",
            transform=ImageTransforms.test()
        )

        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers
        )

        logger.info(
            f"Test DataLoader created: "
            f"{len(dataset)} images"
        )

        return loader