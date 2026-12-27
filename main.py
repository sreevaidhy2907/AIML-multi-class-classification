import torch
from pathlib import Path

from config import *
from seed import set_seed
from data.datamodule import get_dataloaders
from model import get_model
from train import train_model
from evaluate import final_evaluation


def main():

    # --------------------------------------------------
    # Reproducibility
    # --------------------------------------------------

    set_seed(SEED)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\nDevice : {device}")
    print(f"Dataset : {DATASET}")
    print(f"Model   : {MODEL_NAME}")

    # --------------------------------------------------
    # Data
    # --------------------------------------------------

    train_loader, val_loader, test_loader, classes = get_dataloaders(
        DATA_DIR,
        BATCH_SIZE,
        NUM_WORKERS,
        use_randaugment=True,
        balance_classes=False
    )

    print(f"\nNumber of classes: {len(classes)}")

    # --------------------------------------------------
    # Model
    # --------------------------------------------------

    model = get_model(
        MODEL_NAME,
        len(classes)
    ).to(device)

    # --------------------------------------------------
    # Train only if checkpoint doesn't exist
    # --------------------------------------------------

    checkpoint_file = Path(CHECKPOINT_PATH)

    if not checkpoint_file.exists():

        print("\nNo checkpoint found.")
        print("Starting training...\n")

        train_model(
            model,
            train_loader,
            val_loader,
            device,
            EPOCHS_HEAD,
            EPOCHS_FINETUNE,
            LR_HEAD,
            LR_FINETUNE,
            WEIGHT_DECAY,
            CHECKPOINT_PATH,
            MODEL_NAME
        )

    else:

        print("\nCheckpoint already exists.")
        print("Skipping training.")

    # --------------------------------------------------
    # Load Best Model
    # --------------------------------------------------

    print("\nLoading Best Checkpoint...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # --------------------------------------------------
    # Final Evaluation
    # --------------------------------------------------

    print("\nRunning Final Evaluation...\n")

    final_evaluation(
        model,
        test_loader,
        classes,
        device,
        MODEL_NAME
    )

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()
