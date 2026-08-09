from preprocessing.explorer import DatasetExplorer


explorer = DatasetExplorer(
    "datasets/uploaded"
)

summary = explorer.summary()

print("\n========== DATASET EXPLORER ==========")

print("Classes:")
print(summary["classes"])

print("\nImages per class:")
print(summary["images_per_class"])

print("\nTotal images:")
print(summary["total_images"])

print("\nSample dimensions:")

dimensions = explorer.get_image_dimensions(
    max_samples=10
)

print(dimensions)

print("======================================")