from preprocessing.dataset_splitter import DatasetSplitter


splitter = DatasetSplitter(
    source_path="datasets/uploaded/train",
    output_path="datasets/processed",
    train_ratio=0.8,
    validation_ratio=0.1,
    test_ratio=0.1,
    seed=42
)

splitter.split()