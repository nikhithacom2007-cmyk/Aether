"""
===========================================================
AetherVision
Module : Config Manager

Purpose
-------
Centralized configuration manager.

Every module must read configuration
through ConfigManager.

Never hardcode parameters inside modules.

Author : Aether Engineering Team
===========================================================
"""

from pathlib import Path
from typing import Any

import yaml

from utils.logger import get_logger

logger = get_logger(__name__)


class ConfigManager:
    """
    Handles reading YAML configuration files.

    Example
    -------
    >>> config = ConfigManager("configs/training.yaml")
    >>> epochs = config.get("training.epochs")
    """

    def __init__(self, config_path: str):

        self.config_path = Path(config_path)
        self.config = self._load()

    # -----------------------------------------------------

    def _load(self) -> dict:
        """
        Load YAML configuration.
        """

        if not self.config_path.exists():

            logger.error(
                f"Configuration file not found : {self.config_path}"
            )

            raise FileNotFoundError(self.config_path)

        try:

            with open(self.config_path, "r") as file:

                config = yaml.safe_load(file)

            logger.info(
                f"Loaded configuration : {self.config_path.name}"
            )

            return config

        except yaml.YAMLError as error:

            logger.error(error)

            raise

    # -----------------------------------------------------

    def get(self, key: str, default: Any = None):

        """
        Read nested values.

        Example

        training.batch_size
        """

        keys = key.split(".")

        value = self.config

        for item in keys:

            if isinstance(value, dict):

                value = value.get(item)

            else:

                return default

            if value is None:

                return default

        return value

    # -----------------------------------------------------

    def as_dict(self):

        """
        Return entire configuration.
        """

        return self.config