"""
===========================================================
AetherVision

Dataset Type Detector

Purpose
-------
Automatically detect dataset type.

Supported

1. Image Classification
2. Object Detection (YOLO)
3. Segmentation

===========================================================
"""

from pathlib import Path

from utils.logger import get_logger

logger = get_logger(__name__)


class DatasetDetector:

    def __init__(self, dataset_path: str):

        self.dataset_path = Path(dataset_path)

    # -----------------------------------------------------

    def detect(self):

        """
        Detect dataset type.
        """

        if self._is_classification():

            logger.info("Dataset Type : Classification")

            return "classification"

        if self._is_detection():

            logger.info("Dataset Type : Detection")

            return "detection"

        if self._is_segmentation():

            logger.info("Dataset Type : Segmentation")

            return "segmentation"

        logger.error("Unknown Dataset Format")

        raise ValueError("Unsupported dataset format.")

    # -----------------------------------------------------

    def _is_classification(self):

        """
        Typical structure

        train/

            cats/

            dogs/
        """

        train = self.dataset_path / "train"

        if not train.exists():

            return False

        classes = [x for x in train.iterdir() if x.is_dir()]

        return len(classes) > 0

    # -----------------------------------------------------

    def _is_detection(self):

        """
        YOLO Dataset

        images/

        labels/

        data.yaml
        """

        return (

            (self.dataset_path / "images").exists()

            and

            (self.dataset_path / "labels").exists()

            and

            (self.dataset_path / "data.yaml").exists()

        )

    # -----------------------------------------------------

    def _is_segmentation(self):

        """
        Segmentation Dataset

        images/

        masks/
        """

        return (

            (self.dataset_path / "images").exists()

            and

            (self.dataset_path / "masks").exists()

        )