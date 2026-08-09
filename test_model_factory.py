import torch

from models.model_factory import ModelFactory


model = ModelFactory.create(
    name="efficientnet_b0",
    num_classes=2,
    pretrained=False
)

print("\n========== MODEL TEST ==========")

print("Model created successfully.")

print(
    "Classifier output features :",
    model.classifier[1].out_features
)

dummy_input = torch.randn(
    1,
    3,
    224,
    224
)

output = model(dummy_input)

print("Input shape  :", dummy_input.shape)
print("Output shape :", output.shape)

print("================================")