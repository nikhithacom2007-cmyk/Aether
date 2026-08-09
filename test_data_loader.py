from preprocessing.data_loader import DataLoaderFactory


factory = DataLoaderFactory(
    root_path="datasets/processed",
    batch_size=32,
    num_workers=0
)

train_loader = factory.create_train_loader()
validation_loader = factory.create_validation_loader()
test_loader = factory.create_test_loader()

print("\n========== DATALOADER TEST ==========")

images, labels = next(iter(train_loader))

print("Images shape :", images.shape)
print("Labels shape :", labels.shape)
print("Labels       :", labels[:10])

print("Train batches:", len(train_loader))
print("Val batches  :", len(validation_loader))
print("Test batches :", len(test_loader))

print("=====================================")