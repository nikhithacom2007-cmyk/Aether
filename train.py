import torch
import torch.nn as nn

from utils.config import ConfigManager
from preprocessing.data_loader import DataLoaderFactory
from models.model_factory import ModelFactory
from training.trainer import Trainer
from training.checkpoint_manager import CheckpointManager


print("\n========================================")
print("       AETHERVISION REAL TRAINING")
print("========================================")


# ---------------------------------------------------------
# 1. LOAD TRAINING CONFIGURATION
# ---------------------------------------------------------

config = ConfigManager("configs/training.yaml")

epochs = config.get("training.epochs")
batch_size = config.get("training.batch_size")
learning_rate = config.get("training.learning_rate")
num_workers = config.get("training.num_workers")
configured_device = config.get("training.device")


# ---------------------------------------------------------
# 2. SELECT DEVICE
# ---------------------------------------------------------

if configured_device == "auto":

    if torch.cuda.is_available():
        device = "cuda"

    elif torch.backends.mps.is_available():
        device = "mps"

    else:
        device = "cpu"

else:
    device = configured_device


print("\nTraining Configuration")
print("----------------------------------------")
print("Epochs          :", epochs)
print("Batch Size      :", batch_size)
print("Learning Rate   :", learning_rate)
print("Num Workers     :", num_workers)
print("Device          :", device)


# ---------------------------------------------------------
# 3. CREATE DATALOADER FACTORY
# ---------------------------------------------------------

factory = DataLoaderFactory(
    root_path="datasets/processed",
    batch_size=batch_size,
    num_workers=num_workers
)


# ---------------------------------------------------------
# 4. CREATE TRAIN / VALIDATION / TEST LOADERS
# ---------------------------------------------------------

print("\nCreating DataLoaders...")

train_loader = factory.create_train_loader()
validation_loader = factory.create_validation_loader()
test_loader = factory.create_test_loader()


print("\nDataset")
print("----------------------------------------")
print("Train batches :", len(train_loader))
print("Val batches   :", len(validation_loader))
print("Test batches  :", len(test_loader))


# ---------------------------------------------------------
# 5. CREATE MODEL
# ---------------------------------------------------------

print("\nCreating EfficientNet-B0...")

model = ModelFactory.create(
    name="efficientnet_b0",
    num_classes=2
)


# ---------------------------------------------------------
# 6. LOSS FUNCTION
# ---------------------------------------------------------

criterion = nn.CrossEntropyLoss()


# ---------------------------------------------------------
# 7. OPTIMIZER
# ---------------------------------------------------------

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=learning_rate
)


# ---------------------------------------------------------
# 8. CHECKPOINT MANAGER
# ---------------------------------------------------------

checkpoint_manager = CheckpointManager(
    directory="artifacts/checkpoints"
)


# ---------------------------------------------------------
# 9. CREATE TRAINER
# ---------------------------------------------------------

trainer = Trainer(
    model=model,
    train_loader=train_loader,
    validation_loader=validation_loader,
    criterion=criterion,
    optimizer=optimizer,
    checkpoint_manager=checkpoint_manager,
    device=device
)


# ---------------------------------------------------------
# 10. FIRST REAL TRAINING RUN
# ---------------------------------------------------------

print("\n========================================")
print(" STARTING 1-EPOCH REAL DATASET RUN")
print("========================================")

history = trainer.fit(
    epochs=1
)


# ---------------------------------------------------------
# 11. RESULTS
# ---------------------------------------------------------

print("\n========================================")
print("       TRAINING COMPLETED")
print("========================================")

print("\nTrain Loss:")
print(history["train_loss"])

print("\nTrain Accuracy:")
print(history["train_accuracy"])

print("\nValidation Loss:")
print(history["validation_loss"])

print("\nValidation Accuracy:")
print(history["validation_accuracy"])

print("\n========================================")
print("       REAL TRAINING TEST PASSED")
print("========================================")