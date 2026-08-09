import torch
import torch.nn as nn

from preprocessing.data_loader import DataLoaderFactory
from models.model_factory import ModelFactory


print("\n========================================")
print("      AETHERVISION TRAINING SMOKE TEST")
print("========================================")


# --------------------------------------------------
# 1. Create DataLoader
# --------------------------------------------------

factory = DataLoaderFactory(
    root_path="datasets/processed",
    batch_size=32,
    num_workers=0
)

train_loader = factory.create_train_loader()


# --------------------------------------------------
# 2. Get ONE batch
# --------------------------------------------------

images, labels = next(iter(train_loader))

print("\nInput batch")
print("Images :", images.shape)
print("Labels :", labels.shape)


# --------------------------------------------------
# 3. Create Model
# --------------------------------------------------

model = ModelFactory.create(
    name="efficientnet_b0",
    num_classes=2,
    pretrained=False
)


# --------------------------------------------------
# 4. Create Loss
# --------------------------------------------------

criterion = nn.CrossEntropyLoss()


# --------------------------------------------------
# 5. Create Optimizer
# --------------------------------------------------

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# --------------------------------------------------
# 6. Forward Pass
# --------------------------------------------------

print("\nRunning forward pass...")

outputs = model(images)

print("Model output :", outputs.shape)


# --------------------------------------------------
# 7. Calculate Loss
# --------------------------------------------------

loss = criterion(
    outputs,
    labels
)

print("Loss :", loss.item())


# --------------------------------------------------
# 8. Backpropagation
# --------------------------------------------------

print("\nRunning backward pass...")

optimizer.zero_grad()

loss.backward()

print("Gradients calculated successfully.")


# --------------------------------------------------
# 9. Update Weights
# --------------------------------------------------

optimizer.step()

print("Optimizer step completed.")


# --------------------------------------------------
# Final
# --------------------------------------------------

print("\n========================================")
print("       TRAINING STEP SUCCESSFUL ✅")
print("========================================")