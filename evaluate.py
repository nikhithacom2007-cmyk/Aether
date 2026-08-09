import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from preprocessing.data_loader import DataLoaderFactory
from models.model_factory import ModelFactory


print("\n========================================")
print("       AETHERVISION MODEL EVALUATION")
print("========================================")


# ---------------------------------------------------------
# DEVICE
# ---------------------------------------------------------

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

print("\nDevice:", device)


# ---------------------------------------------------------
# TEST DATA
# ---------------------------------------------------------

factory = DataLoaderFactory(
    root_path="datasets/processed",
    batch_size=32,
    num_workers=0
)

test_loader = factory.create_test_loader()

print("Test images:", len(test_loader.dataset))
print("Test batches:", len(test_loader))


# ---------------------------------------------------------
# MODEL
# ---------------------------------------------------------

model = ModelFactory.create(
    name="efficientnet_b0",
    num_classes=2,
    pretrained=False
)


# ---------------------------------------------------------
# LOAD BEST CHECKPOINT
# ---------------------------------------------------------

checkpoint_path = "artifacts/checkpoints/best_model.pth"

checkpoint = torch.load(
    checkpoint_path,
    map_location=device
)

# Your checkpoint stores the model weights
if "model_state_dict" in checkpoint:
    model.load_state_dict(checkpoint["model_state_dict"])
else:
    model.load_state_dict(checkpoint)

model.to(device)
model.eval()

print("\nBest checkpoint loaded:")
print(checkpoint_path)


# ---------------------------------------------------------
# INFERENCE
# ---------------------------------------------------------

all_predictions = []
all_labels = []

print("\nRunning test evaluation...")

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.cpu().numpy()
        )


# ---------------------------------------------------------
# METRICS
# ---------------------------------------------------------

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

matrix = confusion_matrix(
    all_labels,
    all_predictions
)

report = classification_report(
    all_labels,
    all_predictions,
    target_names=["cat", "dog"]
)


# ---------------------------------------------------------
# RESULTS
# ---------------------------------------------------------

print("\n========================================")
print("          TEST RESULTS")
print("========================================")

print("\nTest Accuracy:")
print(f"{accuracy:.4f}")

print(f"\nTest Accuracy Percentage:")
print(f"{accuracy * 100:.2f}%")

print("\nConfusion Matrix:")
print(matrix)

print("\nClassification Report:")
print(report)

print("\n========================================")
print("       EVALUATION COMPLETED")
print("========================================")