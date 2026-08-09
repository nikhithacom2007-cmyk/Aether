from utils.config import ConfigManager

config = ConfigManager("configs/training.yaml")

print(config.get("training.epochs"))

print(config.get("training.batch_size"))

print(config.get("training.optimizer"))