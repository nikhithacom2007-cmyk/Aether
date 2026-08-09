"""
===========================================================
AetherVision
Module: Logger
Author: Aether Engineering Team
Purpose:
Centralized logging utility used across the entire project.

All modules (Dataset Engine, Training Engine,
Evaluation Engine, Dashboard, API, etc.)
must use this logger instead of print().
===========================================================
"""

from pathlib import Path
import logging
from logging.handlers import RotatingFileHandler

# ---------------------------------------------------------
# Create logs directory if it doesn't exist
# ---------------------------------------------------------

LOG_DIR = Path("outputs/logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "aethervision.log"

# ---------------------------------------------------------
# Logger Factory
# ---------------------------------------------------------

def get_logger(name: str) -> logging.Logger:
    """
    Create or return a configured logger.

    Parameters
    ----------
    name : str
        Name of the module requesting the logger.

    Returns
    -------
    logging.Logger
    """

    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # ---------------- Console Handler ----------------

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    # ---------------- File Handler ----------------

    file_handler = RotatingFileHandler(
        LOG_FILE,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )

    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    logger.propagate = False

    return logger