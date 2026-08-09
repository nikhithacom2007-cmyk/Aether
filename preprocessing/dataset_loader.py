"""
===========================================================
AetherVision

Module : Dataset Loader

Purpose
-------
Generic Image Classification Dataset Loader.

Loads image paths and labels from a dataset without
loading all images into memory.

===========================================================
"""

from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from utils.helpers import is_image
from utils.logger import get_logger


logger = get_logger(__name__)


class ImageDataset(Dataset):
    """
    Generic Image Classification Dataset.

    Expected Structure

    datasets/
        processed/
            train/
                cat/
                dog/

            validation/
                cat/
                dog/

            test/
                cat/
                dog/
    """

    def __init__(
        self,
        dataset_path: str,
        split: str = "train",
        transform=None
    ):
        """
        Parameters
        ----------
        dataset_path : str
            Root dataset folder.

        split : str
            Dataset split:
            train, validation or test.

        transform : callable
            Image transformations.
        """

        self.dataset_path = Path(dataset_path)
        self.split = split
        self.transform = transform

        self.samples = []
        self.classes = []
        self.class_to_index = {}

        self._prepare_dataset()

    # --------------------------------------------------

    def _prepare_dataset(self):
        """
        Read dataset structure and store image paths.
        """

        split_folder = self.dataset_path / self.split

        if not split_folder.exists():

            raise FileNotFoundError(
                f"Dataset split not found: {split_folder}"
            )

        classes = sorted(
            folder.name
            for folder in split_folder.iterdir()
            if folder.is_dir()
        )

        if not classes:

            raise ValueError(
                f"No class folders found in: {split_folder}"
            )

        self.classes = classes

        self.class_to_index = {
            class_name: index
            for index, class_name in enumerate(classes)
        }

        logger.info(
            f"Split : {self.split}"
        )

        logger.info(
            f"Detected Classes : {self.classes}"
        )

        for class_name in self.classes:

            class_folder = (
                split_folder / class_name
            )

            for image_path in class_folder.iterdir():

                if (
                    image_path.is_file()
                    and is_image(image_path)
                ):

                    self.samples.append(
                        (
                            image_path,
                            self.class_to_index[
                                class_name
                            ]
                        )
                    )

        logger.info(
            f"Loaded {len(self.samples)} images."
        )

    # --------------------------------------------------

    def __len__(self):
        """
        Total number of images.
        """

        return len(self.samples)

    # --------------------------------------------------

    def __getitem__(self, index):
        """
        Load one image and its label.

        Returns
        -------
        image
        label
        """

        image_path, label = self.samples[index]

        image = Image.open(
            image_path
        ).convert("RGB")

        if self.transform:

            image = self.transform(image)

        return image, label