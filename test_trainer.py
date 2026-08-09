import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Subset

from preprocessing.data_loader import DataLoaderFactory
from models.model_factory import ModelFactory
from training.trainer import Trainer
from training.checkpoint_manager import CheckpointManager


print("\n========================================")
print("      AETHERVISION TRAINER SMOKE TEST")
print("========================================")


# ==================================================
# 1. CREATE FULL DATA LOADERS
# ==================================================

factory = DataLoaderFactory(
    root_path="datasets/processed",
    batch_size=32,
    num_workers=0
)

full_train_loader = factory.create_train_loader()

full_validation_loader = (
    factory.create_validation_loader()
)


# ==================================================
# 2. CREATE TINY TRAINING SUBSET
# ==================================================

train_size = min(
    128,
    len(full_train_loader.dataset)
)

validation_size = min(
    64,
    len(full_validation_loader.dataset)
)


train_indices = range(train_size)

validation_indices = range(
    validation_size
)


train_subset = Subset(
    full_train_loader.dataset,
    train_indices
)

validation_subset = Subset(
    full_validation_loader.dataset,
    validation_indices
)


# ==================================================
# 3. CREATE SMALL DATA LOADERS
# ==================================================

train_loader = DataLoader(
    train_subset,
    batch_size=32,
    shuffle=True,
    num_workers=0
)

validation_loader = DataLoader(
    validation_subset,
    batch_size=32,
    shuffle=False,
    num_workers=0
)


print("\nTiny Dataset")
print("Training images   :", len(train_subset))
print("Validation images :", len(validation_subset))
print("Training batches  :", len(train_loader))
print("Validation batches:", len(validation_loader))


# ==================================================
# 4. CREATE MODEL
# ==================================================

model = ModelFactory.create(
    name="efficientnet_b0",
    num_classes=2,
    pretrained=False
)


# ==================================================
# 5. LOSS FUNCTION
# ==================================================

criterion = nn.CrossEntropyLoss()


# ==================================================
# 6. OPTIMIZER
# ==================================================

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# ==================================================
# 7. CHECKPOINT MANAGER
# ==================================================

checkpoint_manager = CheckpointManager(
    "artifacts/checkpoints"
)


# ==================================================
# 8. CREATE TRAINER
# ==================================================

trainer = Trainer(
    model=model,
    train_loader=train_loader,
    validation_loader=validation_loader,
    criterion=criterion,
    optimizer=optimizer,
    checkpoint_manager=checkpoint_manager
)


print("\nTrainer Device:")
print(trainer.device)


# ==================================================
# 9. TRAIN FOR ONE EPOCH
# ==================================================

print("\nStarting tiny training run...")

history = trainer.fit(
    epochs=1
)


# ==================================================
# 10. DISPLAY RESULTS
# ==================================================

print("\n========================================")
print("          TRAINING RESULTS")
print("========================================")

print(
    "Train Loss:",
    history["train_loss"]
)

print(
    "Train Accuracy:",
    history["train_accuracy"]
)

print(
    "Validation Loss:",
    history["validation_loss"]
)

print(
    "Validation Accuracy:",
    history["validation_accuracy"]
)


# ==================================================
# 11. CHECK CHECKPOINTS
# ==================================================

print("\n========================================")
print("          CHECKPOINT RESULTS")
print("========================================")

print(
    "Latest checkpoint:",
    checkpoint_manager.latest_path.exists()
)

print(
    "Best checkpoint:",
    checkpoint_manager.best_path.exists()
)


print("\n========================================")
print("       TRAINER SMOKE TEST PASSED ✅")
print("========================================")