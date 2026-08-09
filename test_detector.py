from preprocessing.dataset_detector import DatasetDetector

detector = DatasetDetector("datasets/uploaded")

print(detector.detect())