DATA_DIR = "dataset/animals"

IMAGE_SIZE = 224
BATCH_SIZE = 64
EPOCHS_HEAD = 5
EPOCHS_FINETUNE = 10

LR_HEAD = 1e-3
LR_FINETUNE = 1e-4
WEIGHT_DECAY = 1e-4

NUM_WORKERS = 4
SEED = 42

MODEL_NAME = "resnet18"   # baseline for animals