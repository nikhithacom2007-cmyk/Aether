"""
===========================================================
AetherVision

Module : Dataset Explorer

Purpose
-------
Inspect an image classification dataset before training.

Provides:
- Class information
- Image counts
- Image dimensions
- Sample image paths
===========================================================
"""

from pathlib import Path
from collections import Counter

from PIL import Image

from utils.helpers import is_image
from utils.logger import get_logger


logger = get_logger(__name__)


class DatasetExplorer:

    def __init__(self, dataset_path: str):

        self.dataset_path = Path(dataset_path)

    # --------------------------------------------------

    def get_classes(self):

        train_folder = self.dataset_path / "train"

        classes = sorted(
            folder.name
            for folder in train_folder.iterdir()
            if folder.is_dir()
        )

        return classes

    # --------------------------------------------------

    def count_images(self):

        train_folder = self.dataset_path / "train"

        counts = {}

        for class_folder in train_folder.iterdir():

            if not class_folder.is_dir():
                continue

            count = sum(
                1
                for file in class_folder.iterdir()
                if file.is_file() and is_image(file)
            )

            counts[class_folder.name] = count

        return counts

    # --------------------------------------------------

    def get_total_images(self):

        counts = self.count_images()

        return sum(counts.values())

    # --------------------------------------------------

    def get_image_dimensions(self, max_samples=100):

        train_folder = self.dataset_path / "train"

        dimensions = []

        inspected = 0

        for class_folder in train_folder.iterdir():

            if not class_folder.is_dir():
                continue

            for image_path in class_folder.iterdir():

                if not image_path.is_file():
                    continue

                if not is_image(image_path):
                    continue

                try:

                    with Image.open(image_path) as image:

                        dimensions.append(image.size)

                    inspected += 1

                    if inspected >= max_samples:
                        return dimensions

                except Exception as error:

                    logger.warning(
                        f"Could not inspect {image_path.name}: {error}"
                    )

        return dimensions

    # --------------------------------------------------

    def summary(self):

        classes = self.get_classes()

        counts = self.count_images()

        total = sum(counts.values())

        logger.info(
            f"Dataset contains {total} images."
        )

        return {
            "classes": classes,
            "images_per_class": counts,
            "total_images": total
        }