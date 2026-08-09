import sys
from pathlib import Path

import torch
from PIL import Image

from models.model_factory import ModelFactory
from preprocessing.transforms import ImageTransforms


# =========================================================
# AETHERVISION IMAGE INFERENCE
# =========================================================

CHECKPOINT_PATH = "artifacts/checkpoints/best_model.pth"

CLASS_NAMES = ["cat", "dog"]


# ---------------------------------------------------------
# DEVICE
# ---------------------------------------------------------

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")


# ---------------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------------

def load_model():

    model = ModelFactory.create(
        name="efficientnet_b0",
        num_classes=len(CLASS_NAMES),
        pretrained=False
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE
    )

    if "model_state_dict" in checkpoint:
        model.load_state_dict(
            checkpoint["model_state_dict"]
        )
    else:
        model.load_state_dict(checkpoint)

    model.to(DEVICE)
    model.eval()

    return model


# ---------------------------------------------------------
# PREDICT IMAGE
# ---------------------------------------------------------

def predict_image(model, image_path):

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    image = Image.open(image_path).convert("RGB")

    transform = ImageTransforms.test()

    image_tensor = transform(image)

    # Add batch dimension
    image_tensor = image_tensor.unsqueeze(0)

    image_tensor = image_tensor.to(DEVICE)

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidence, predicted_class = (
            torch.max(probabilities, dim=1)
        )

    predicted_class = predicted_class.item()

    confidence = confidence.item()

    return (
        CLASS_NAMES[predicted_class],
        confidence
    )


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    if len(sys.argv) != 2:

        print(
            "\nUsage:"
        )

        print(
            "python inference/predict.py <image_path>"
        )

        print(
            "\nExample:"
        )

        print(
            "python inference/predict.py "
            "datasets/processed/test/cat/1.jpg"
        )

        return

    image_path = sys.argv[1]

    print("\n========================================")
    print("       AETHERVISION INFERENCE")
    print("========================================")

    print("\nDevice :", DEVICE)

    model = load_model()

    print("Model  : EfficientNet-B0")

    predicted_class, confidence = predict_image(
        model,
        image_path
    )

    print("\nImage:")
    print(image_path)

    print("\nPrediction")
    print("----------------------------------------")

    print(
        f"Class      : {predicted_class.upper()}"
    )

    print(
        f"Confidence : {confidence * 100:.2f}%"
    )

    print("\n========================================")
    print("       INFERENCE COMPLETED")
    print("========================================")


if __name__ == "__main__":
    main()