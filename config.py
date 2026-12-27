import os
import torch

# ==========================================================
# PROJECT
# ==========================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

# ==========================================================
# DATASET
# Change ONLY this line
# ==========================================================

DATASET = "butterflies" #animals
# DATASET = "butterflies"
# DATASET = "imagenet10"

AVAILABLE_DATASETS = [
    "animals",
    "butterflies",
    "imagenet10"
]

if DATASET not in AVAILABLE_DATASETS:
    raise ValueError(f"Unsupported dataset: {DATASET}")

# ==========================================================
# MODEL
# Change ONLY this line
# ==========================================================

MODEL_NAME = "seresnet50"

AVAILABLE_MODELS = [
    "alexnet",
    "vgg16",
    "resnet18",
    "resnet34",
    "convnext_tiny",
    "seresnet50"
]

if MODEL_NAME not in AVAILABLE_MODELS:
    raise ValueError(f"Unsupported model: {MODEL_NAME}")

# ==========================================================
# TRAIN / EVALUATE
# ==========================================================

TRAIN_MODEL = True
# Set False to skip training and evaluate an existing checkpoint

# ==========================================================
# PATHS
# ==========================================================

DATA_ROOT = os.path.join(PROJECT_ROOT, "dataset")
DATA_DIR = os.path.join(DATA_ROOT, DATASET)

OUTPUT_ROOT = os.path.join(PROJECT_ROOT, "outputs")
OUTPUT_DIR = os.path.join(OUTPUT_ROOT, DATASET)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================================
# OUTPUT FILES
# ==========================================================

CHECKPOINT_PATH = os.path.join(
    OUTPUT_DIR,
    f"{MODEL_NAME}_best.pth"
)

CLASSIFICATION_REPORT_PATH = os.path.join(
    OUTPUT_DIR,
    f"{MODEL_NAME}_classification_report.txt"
)

CONFUSION_MATRIX_PATH = os.path.join(
    OUTPUT_DIR,
    f"{MODEL_NAME}_confusion_matrix.png"
)

CONFUSION_MATRIX_CSV = os.path.join(
    OUTPUT_DIR,
    f"{MODEL_NAME}_confusion_matrix.csv"
)

LOSS_CURVE_PATH = os.path.join(
    OUTPUT_DIR,
    f"{MODEL_NAME}_loss_curve.png"
)

F1_CURVE_PATH = os.path.join(
    OUTPUT_DIR,
    f"{MODEL_NAME}_f1_curve.png"
)

HISTORY_CSV_PATH = os.path.join(
    OUTPUT_DIR,
    f"{MODEL_NAME}_history.csv"
)

METRICS_PATH = os.path.join(
    OUTPUT_DIR,
    f"{MODEL_NAME}_metrics.csv"
)

# ==========================================================
# IMAGE SETTINGS
# ==========================================================

IMAGE_SIZE = 224

# ==========================================================
# TRAINING
# ==========================================================

BATCH_SIZE = 64

EPOCHS_HEAD = 5
EPOCHS_FINETUNE = 10

LR_HEAD = 1e-3
LR_FINETUNE = 1e-4

WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1

if MODEL_NAME == "seresnet50":
    LR_HEAD = 1e-3
    LR_FINETUNE = 1e-5


# ==========================================================
# DATALOADER
# ==========================================================

NUM_WORKERS = 0        # Windows

PIN_MEMORY = torch.cuda.is_available()

# ==========================================================
# RANDOMNESS
# ==========================================================

SEED = 42

# ==========================================================
# DEVICE
# ==========================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
