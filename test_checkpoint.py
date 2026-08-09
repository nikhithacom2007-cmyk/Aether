import torch
import torch.nn as nn

from training.checkpoint_manager import CheckpointManager


print("\n========================================")
print("     AETHERVISION CHECKPOINT TEST")
print("========================================")


# Create a tiny model
model = nn.Linear(10, 2)

# Create optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# Create checkpoint manager
manager = CheckpointManager(
    "artifacts/checkpoints"
)


# Save latest + best
manager.save(
    model=model,
    optimizer=optimizer,
    epoch=1,
    validation_accuracy=0.90,
    is_best=True
)


print("\nCheckpoint files:")

print(
    "Best checkpoint exists :",
    manager.best_path.exists()
)

print(
    "Latest checkpoint exists :",
    manager.latest_path.exists()
)


# Test loading
checkpoint = manager.load(
    manager.best_path,
    model,
    optimizer
)


print("\nLoaded checkpoint:")

print(
    "Epoch :",
    checkpoint["epoch"]
)

print(
    "Validation Accuracy :",
    checkpoint["validation_accuracy"]
)


print("\n========================================")
print("   CHECKPOINT TEST SUCCESSFUL ✅")
print("========================================")