from utils.config import ConfigManager

print("\n========================================")
print("   AETHERVISION TRAINING CONFIG TEST")
print("========================================")

config = ConfigManager("configs/training.yaml")

epochs = config.get("training.epochs")
batch_size = config.get("training.batch_size")
learning_rate = config.get("training.learning_rate")
optimizer = config.get("training.optimizer")
scheduler = config.get("training.scheduler")
early_stopping = config.get("training.early_stopping")
patience = config.get("training.patience")
num_workers = config.get("training.num_workers")
device = config.get("training.device")
save_best_only = config.get("training.save_best_only")

print("\nTraining Configuration")
print("----------------------------------------")
print("Epochs          :", epochs)
print("Batch Size      :", batch_size)
print("Learning Rate   :", learning_rate)
print("Optimizer       :", optimizer)
print("Scheduler       :", scheduler)
print("Early Stopping  :", early_stopping)
print("Patience        :", patience)
print("Num Workers     :", num_workers)
print("Device          :", device)
print("Save Best Only  :", save_best_only)

assert epochs == 25
assert batch_size == 32
assert learning_rate == 0.001
assert optimizer == "Adam"
assert scheduler == "CosineAnnealingLR"
assert early_stopping is True
assert patience == 5
assert num_workers == 4
assert device == "auto"
assert save_best_only is True

print("\n========================================")
print(" TRAINING CONFIG TEST PASSED")
print("========================================")
