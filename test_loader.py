from preprocessing.dataset_loader import ImageDataset


for split in ["train", "validation", "test"]:

    print(f"\n========== {split.upper()} ==========")

    dataset = ImageDataset(
        "datasets/processed",
        split=split
    )

    print("Classes:")
    print(dataset.classes)

    print("Class Mapping:")
    print(dataset.class_to_index)

    print("Number of Images:")
    print(len(dataset))