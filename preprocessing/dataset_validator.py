"""
===========================================================
AetherVision

Dataset Validator

Purpose
-------
Validate uploaded datasets before training.

===========================================================
"""

from pathlib import Path

from utils.helpers import is_image
from utils.logger import get_logger

logger = get_logger(__name__)


class DatasetValidator:

    def __init__(self, dataset_path: str):

        self.dataset_path = Path(dataset_path)

    # --------------------------------------------------

    def validate(self):

        """
        Validate classification dataset.
        """

        self._check_dataset_exists()

        self._check_train_folder()

        self._check_class_folders()

        logger.info("Dataset Validation Successful")

        return True

    # --------------------------------------------------

    def _check_dataset_exists(self):

        if not self.dataset_path.exists():

            raise FileNotFoundError(
                f"{self.dataset_path} not found."
            )

    # --------------------------------------------------

    def _check_train_folder(self):

        train = self.dataset_path / "train"

        if not train.exists():

            raise ValueError(
                "train folder not found."
            )

    # --------------------------------------------------

    def _check_class_folders(self):

        train = self.dataset_path / "train"

        classes = [x for x in train.iterdir() if x.is_dir()]

        if len(classes) == 0:

            raise ValueError(
                "No class folders found."
            )

        logger.info(
            f"Classes Found : {len(classes)}"
        )

        for cls in classes:

            images = [
                file
                for file in cls.iterdir()
                if file.is_file()
            ]

            if len(images) == 0:

                raise ValueError(
                    f"{cls.name} has no images."
                )

            for image in images:

                if not is_image(image):

                    raise ValueError(
                        f"Unsupported file : {image.name}"
                    )

        logger.info("Image Validation Successful")