from PIL import Image

from preprocessing.transforms import ImageTransforms


image_path = "datasets/uploaded/train/cat/0.jpg"

image = Image.open(image_path).convert("RGB")

transform = ImageTransforms.training()

tensor = transform(image)

print("Original image size :", image.size)
print("Tensor shape        :", tensor.shape)
print("Tensor dtype        :", tensor.dtype)
print("Tensor minimum      :", tensor.min().item())
print("Tensor maximum      :", tensor.max().item())