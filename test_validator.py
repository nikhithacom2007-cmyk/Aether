from preprocessing.dataset_validator import DatasetValidator

validator = DatasetValidator("datasets/uploaded")

print(validator.validate())