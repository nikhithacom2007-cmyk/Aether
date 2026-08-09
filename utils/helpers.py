"""
===========================================================
AetherVision
Module : Helper Utilities

Purpose
-------
Reusable helper functions used across the project.

Author : Aether Engineering Team
===========================================================
"""

from pathlib import Path
from datetime import datetime

from utils.logger import get_logger

logger = get_logger(__name__)

# ----------------------------------------------------------
# Supported image formats
# ----------------------------------------------------------

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp"
}


# ----------------------------------------------------------
# Create Directory
# ----------------------------------------------------------

def create_directory(path: str | Path) -> Path:
    """
    Create directory if it does not exist.

    Parameters
    ----------
    path : str | Path

    Returns
    -------
    Path
    """

    directory = Path(path)

    directory.mkdir(parents=True, exist_ok=True)

    logger.info(f"Directory ready : {directory}")

    return directory


# ----------------------------------------------------------
# Check File Exists
# ----------------------------------------------------------

def file_exists(path: str | Path) -> bool:
    """
    Check whether file exists.
    """

    return Path(path).exists()


# ----------------------------------------------------------
# Current Timestamp
# ----------------------------------------------------------

def get_timestamp() -> str:
    """
    Returns current timestamp.

    Example

    20260802_153010
    """

    return datetime.now().strftime("%Y%m%d_%H%M%S")


# ----------------------------------------------------------
# Is Image?
# ----------------------------------------------------------

def is_image(path: str | Path) -> bool:
    """
    Check if file is a supported image.
    """

    path = Path(path)
    suffix = path.suffix.lower()

    if suffix not in IMAGE_EXTENSIONS:
        return False

    if path.exists():
        try:
            return path.stat().st_size > 0
        except OSError:
            return False

    return True