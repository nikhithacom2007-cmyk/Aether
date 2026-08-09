"""
===========================================================
AetherVision

Module : Trainer

Purpose
-------
Core training engine for AetherVision.

Responsibilities
----------------
1. Train the model for one epoch.
2. Validate the model.
3. Calculate loss and accuracy.
4. Perform backpropagation.
5. Update model parameters.
6. Track training history.
7. Save latest and best checkpoints.

===========================================================
"""

import torch

from utils.logger import get_logger


logger = get_logger(__name__)


class Trainer:
    """
    AetherVision training engine.
    """

    def __init__(
        self,
        model,
        train_loader,
        validation_loader,
        criterion,
        optimizer,
        checkpoint_manager=None,
        device=None
    ):
        """
        Parameters
        ----------
        model :
            PyTorch model.

        train_loader :
            Training DataLoader.

        validation_loader :
            Validation DataLoader.

        criterion :
            Loss function.

        optimizer :
            Optimization algorithm.

        checkpoint_manager :
            Handles model checkpoints.

        device :
            CPU or CUDA device.
        """

        self.model = model

        self.train_loader = train_loader

        self.validation_loader = validation_loader

        self.criterion = criterion

        self.optimizer = optimizer

        self.checkpoint_manager = checkpoint_manager

        # ------------------------------------------------
        # Select device
        # ------------------------------------------------
        

        if device is None:

            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
    

            


            

        else:

            self.device = torch.device(device)

        # Move model to selected device
        self.model.to(self.device)

        # ------------------------------------------------
        # Training state
        # ------------------------------------------------

        self.best_validation_accuracy = 0.0

        # ------------------------------------------------
        # Training history
        # ------------------------------------------------

        self.history = {

            "train_loss": [],

            "train_accuracy": [],

            "validation_loss": [],

            "validation_accuracy": []
        }

        logger.info(
            f"Trainer initialized on {self.device}"
        )

    # ====================================================
    # TRAIN ONE EPOCH
    # ====================================================

    def train_one_epoch(self):
        """
        Train the model for one complete epoch.

        Returns
        -------
        average_loss : float
        accuracy : float
        """

        # Put model into training mode
        self.model.train()

        total_loss = 0.0

        correct = 0

        total = 0

        # ------------------------------------------------
        # Iterate through training batches
        # ------------------------------------------------

        for images, labels in self.train_loader:

            # Move data to device
            images = images.to(self.device)

            labels = labels.to(self.device)

            # ------------------------------------------------
            # Clear old gradients
            # ------------------------------------------------

            self.optimizer.zero_grad()

            # ------------------------------------------------
            # Forward pass
            # ------------------------------------------------

            outputs = self.model(images)

            # ------------------------------------------------
            # Calculate loss
            # ------------------------------------------------

            loss = self.criterion(
                outputs,
                labels
            )

            # ------------------------------------------------
            # Backpropagation
            # ------------------------------------------------

            loss.backward()

            # ------------------------------------------------
            # Update model weights
            # ------------------------------------------------

            self.optimizer.step()

            # ------------------------------------------------
            # Track loss
            # ------------------------------------------------

            total_loss += loss.item()

            # ------------------------------------------------
            # Calculate predictions
            # ------------------------------------------------

            predictions = outputs.argmax(
                dim=1
            )

            # ------------------------------------------------
            # Count correct predictions
            # ------------------------------------------------

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

        # ------------------------------------------------
        # Calculate average loss
        # ------------------------------------------------

        if len(self.train_loader) > 0:

            average_loss = (
                total_loss
                / len(self.train_loader)
            )

        else:

            average_loss = 0.0

        # ------------------------------------------------
        # Calculate accuracy
        # ------------------------------------------------

        if total > 0:

            accuracy = correct / total

        else:

            accuracy = 0.0

        return average_loss, accuracy

    # ====================================================
    # VALIDATION
    # ====================================================

    def validate(self):
        """
        Evaluate the model on validation data.

        Returns
        -------
        average_loss : float
        accuracy : float
        """

        # Put model into evaluation mode
        self.model.eval()

        total_loss = 0.0

        correct = 0

        total = 0

        # ------------------------------------------------
        # Disable gradient calculation
        # ------------------------------------------------

        with torch.no_grad():

            for images, labels in self.validation_loader:

                # Move data to device
                images = images.to(self.device)

                labels = labels.to(self.device)

                # ------------------------------------------------
                # Forward pass
                # ------------------------------------------------

                outputs = self.model(images)

                # ------------------------------------------------
                # Calculate loss
                # ------------------------------------------------

                loss = self.criterion(
                    outputs,
                    labels
                )

                total_loss += loss.item()

                # ------------------------------------------------
                # Predictions
                # ------------------------------------------------

                predictions = outputs.argmax(
                    dim=1
                )

                # ------------------------------------------------
                # Accuracy
                # ------------------------------------------------

                correct += (
                    predictions == labels
                ).sum().item()

                total += labels.size(0)

        # ------------------------------------------------
        # Average validation loss
        # ------------------------------------------------

        if len(self.validation_loader) > 0:

            average_loss = (
                total_loss
                / len(self.validation_loader)
            )

        else:

            average_loss = 0.0

        # ------------------------------------------------
        # Validation accuracy
        # ------------------------------------------------

        if total > 0:

            accuracy = correct / total

        else:

            accuracy = 0.0

        return average_loss, accuracy

    # ====================================================
    # FULL TRAINING
    # ====================================================

    def fit(self, epochs):
        """
        Train the model for multiple epochs.

        Parameters
        ----------
        epochs : int
            Number of training epochs.

        Returns
        -------
        history : dict
            Training metrics.
        """

        logger.info(
            f"Starting training for {epochs} epochs."
        )

        # ------------------------------------------------
        # Epoch loop
        # ------------------------------------------------

        for epoch in range(epochs):

            current_epoch = epoch + 1

            logger.info(
                f"Starting Epoch "
                f"{current_epoch}/{epochs}"
            )

            # =================================================
            # TRAIN
            # =================================================

            train_loss, train_accuracy = (
                self.train_one_epoch()
            )

            # =================================================
            # VALIDATE
            # =================================================

            validation_loss, validation_accuracy = (
                self.validate()
            )

            # =================================================
            # CHECK WHETHER THIS IS THE BEST MODEL
            # =================================================

            is_best = (
                validation_accuracy
                > self.best_validation_accuracy
            )

            # =================================================
            # UPDATE BEST SCORE
            # =================================================

            if is_best:

                self.best_validation_accuracy = (
                    validation_accuracy
                )

            # =================================================
            # STORE HISTORY
            # =================================================

            self.history[
                "train_loss"
            ].append(train_loss)

            self.history[
                "train_accuracy"
            ].append(train_accuracy)

            self.history[
                "validation_loss"
            ].append(validation_loss)

            self.history[
                "validation_accuracy"
            ].append(validation_accuracy)

            # =================================================
            # LOG METRICS
            # =================================================

            logger.info(
                f"Epoch {current_epoch}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Train Accuracy: "
                f"{train_accuracy:.4f} | "
                f"Validation Loss: "
                f"{validation_loss:.4f} | "
                f"Validation Accuracy: "
                f"{validation_accuracy:.4f}"
            )

            # =================================================
            # SAVE CHECKPOINT
            # =================================================

            if self.checkpoint_manager is not None:

                self.checkpoint_manager.save(

                    model=self.model,

                    optimizer=self.optimizer,

                    epoch=current_epoch,

                    validation_accuracy=(
                        validation_accuracy
                    ),

                    is_best=is_best
                )

            # =================================================
            # BEST MODEL MESSAGE
            # =================================================

            if is_best:

                logger.info(
                    "New best validation accuracy: "
                    f"{validation_accuracy:.4f}"
                )

        # ------------------------------------------------
        # Training completed
        # ------------------------------------------------

        logger.info(
            "Training completed."
        )

        return self.history