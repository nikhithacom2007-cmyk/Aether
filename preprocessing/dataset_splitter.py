"""
===========================================================
AetherVision

Module : Dataset Splitter

Purpose
-------
Split an image classification dataset into:

    train
    validation
    test

The splitter works class-by-class so that every split
preserves the class distribution.

===========================================================
"""

import random
import shutil
from pathlib import Path

from utils.helpers import is_image, create_directory
from utils.logger import get_logger


logger = get_logger(__name__)


class DatasetSplitter:

    def __init__(
        self,
        source_path: str,
        output_path: str,
        train_ratio: float = 0.8,
        validation_ratio: float = 0.1,
        test_ratio: float = 0.1,
        seed: int = 42
    ):

        self.source_path = Path(source_path)
        self.output_path = Path(output_path)

        self.train_ratio = train_ratio
        self.validation_ratio = validation_ratio
        self.test_ratio = test_ratio

        self.seed = seed

        self._validate_ratios()

    # --------------------------------------------------

    def _validate_ratios(self):

        total = (
            self.train_ratio
            + self.validation_ratio
            + self.test_ratio
        )

        if abs(total - 1.0) > 1e-6:

            raise ValueError(
                "Train, validation and test ratios "
                "must add up to 1.0"
            )

    # --------------------------------------------------

    def _get_classes(self):

        classes = [
            folder
            for folder in self.source_path.iterdir()
            if folder.is_dir()
        ]

        if not classes:

            raise ValueError(
                "No class folders found."
            )

        return sorted(classes)

    # --------------------------------------------------

    def _get_images(self, class_folder):

        images = [
            image
            for image in class_folder.iterdir()
            if image.is_file()
            and is_image(image)
        ]

        if not images:

            raise ValueError(
                f"No valid images found in "
                f"{class_folder.name}"
            )

        return images

    # --------------------------------------------------

    def _split_images(self, images):

        random.Random(self.seed).shuffle(images)

        total = len(images)

        train_end = int(
            total * self.train_ratio
        )

        validation_end = train_end + int(
            total * self.validation_ratio
        )

        train_images = images[:train_end]

        validation_images = images[
            train_end:validation_end
        ]

        test_images = images[
            validation_end:
        ]

        return (
            train_images,
            validation_images,
            test_images
        )

    # --------------------------------------------------

    def _copy_images(
        self,
        images,
        split_name,
        class_name
    ):

        destination = (
            self.output_path
            / split_name
            / class_name
        )

        create_directory(destination)

        for image in images:

            shutil.copy2(
                image,
                destination / image.name
            )

    # --------------------------------------------------

    def split(self):

        logger.info(
            "Starting dataset split..."
        )

        classes = self._get_classes()

        for class_folder in classes:

            class_name = class_folder.name

            images = self._get_images(
                class_folder
            )

            (
                train_images,
                validation_images,
                test_images
            ) = self._split_images(images)

            self._copy_images(
                train_images,
                "train",
                class_name
            )

            self._copy_images(
                validation_images,
                "validation",
                class_name
            )

            self._copy_images(
                test_images,
                "test",
                class_name
            )

            logger.info(
                f"{class_name}: "
                f"{len(train_images)} train, "
                f"{len(validation_images)} validation, "
                f"{len(test_images)} test"
            )

        logger.info(
            "Dataset splitting completed."
        )