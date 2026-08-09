"""
===========================================================
AetherVision

Module : Checkpoint Manager

Purpose
-------
Save and load training state.

===========================================================
"""

from pathlib import Path

import torch

from utils.logger import get_logger


logger = get_logger(__name__)


class CheckpointManager:

    def __init__(
        self,
        directory="artifacts/checkpoints"
    ):

        self.directory = Path(directory)

        self.directory.mkdir(
            parents=True,
            exist_ok=True
        )

        self.best_path = (
            self.directory / "best_model.pth"
        )

        self.latest_path = (
            self.directory / "latest_model.pth"
        )

    # ==================================================
    # SAVE CHECKPOINT
    # ==================================================

    def save(
        self,
        model,
        optimizer,
        epoch,
        validation_accuracy,
        is_best
    ):

        checkpoint = {

            "epoch": epoch,

            "model_state_dict":
                model.state_dict(),

            "optimizer_state_dict":
                optimizer.state_dict(),

            "validation_accuracy":
                validation_accuracy
        }

        # Always save latest checkpoint
        torch.save(
            checkpoint,
            self.latest_path
        )

        logger.info(
            f"Latest checkpoint saved: epoch {epoch}"
        )

        # Save best checkpoint only when required
        if is_best:

            torch.save(
                checkpoint,
                self.best_path
            )

            logger.info(
                "New best checkpoint saved."
            )

    # ==================================================
    # LOAD CHECKPOINT
    # ==================================================

    def load(
        self,
        path,
        model,
        optimizer=None
    ):

        path = Path(path)

        if not path.exists():

            raise FileNotFoundError(
                f"Checkpoint not found: {path}"
            )

        checkpoint = torch.load(
            path,
            map_location="cpu"
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        if optimizer is not None:

            optimizer.load_state_dict(
                checkpoint["optimizer_state_dict"]
            )

        logger.info(
            f"Checkpoint loaded: {path}"
        )

        return checkpoint