import os
import csv
import time
from pathlib import Path
from config import OUTPUT_DIR
from typing import List, Tuple

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from tqdm import tqdm



# ==========================================================
# Train for One Epoch
# ==========================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device
) -> float:

    model.train()

    running_loss = 0.0

    progress = tqdm(
        loader,
        desc="Training",
        leave=False
    )

    for images, labels in progress:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        progress.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    return running_loss / len(loader)


# ==========================================================
# Validation
# ==========================================================

def validate(
    model,
    loader,
    criterion,
    device
) -> Tuple[float, float]:

    model.eval()

    running_loss = 0.0

    predictions = []
    targets = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item()

            predictions.extend(
                outputs.argmax(dim=1).cpu().numpy()
            )

            targets.extend(
                labels.cpu().numpy()
            )

    val_loss = running_loss / len(loader)

    macro_f1 = f1_score(
        targets,
        predictions,
        average="macro"
    )

    return val_loss, macro_f1


# ==========================================================
# Classifier Head
# ==========================================================

def get_head_parameters(model):

    # ResNet / SE-ResNet

    if hasattr(model, "fc"):
        return model.fc.parameters()

    # AlexNet / VGG / ConvNeXt

    if hasattr(model, "classifier"):
        return model.classifier[-1].parameters()

    raise ValueError(
        "Unsupported model architecture."
    )


# ==========================================================
# Create Output Directory
# ==========================================================

def create_output_directory():

    output_dir = Path(OUTPUT_DIR)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    return output_dir


# ==========================================================
# Save Learning Curves
# ==========================================================

def save_learning_curves(
    train_losses: List[float],
    val_losses: List[float],
    val_f1_scores: List[float],
    model_name: str,
    output_dir: Path
):

    epochs = range(
        1,
        len(train_losses) + 1
    )

    # ----------------------------------
    # Loss Curve
    # ----------------------------------

    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        train_losses,
        marker="o",
        linewidth=2,
        label="Training Loss"
    )

    plt.plot(
        epochs,
        val_losses,
        marker="s",
        linewidth=2,
        label="Validation Loss"
    )

    plt.xlabel("Epoch")

    plt.ylabel("Loss")

    plt.title(
        f"{model_name} Loss Curve"
    )

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        output_dir /
        f"{model_name}_loss_curve.png",
        dpi=300
    )

    plt.close()

    # ----------------------------------
    # Validation Macro-F1 Curve
    # ----------------------------------

    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        val_f1_scores,
        marker="o",
        linewidth=2,
        label="Validation Macro-F1"
    )

    plt.xlabel("Epoch")

    plt.ylabel("Macro-F1")

    plt.title(
        f"{model_name} Validation Macro-F1"
    )

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        output_dir /
        f"{model_name}_f1_curve.png",
        dpi=300
    )

    plt.close()

# ==========================================================
# Save Training History
# ==========================================================

def save_history_csv(
    train_losses: List[float],
    val_losses: List[float],
    val_f1_scores: List[float],
    model_name: str,
    output_dir: Path
):

    csv_path = output_dir / f"{model_name}_history.csv"

    with open(csv_path, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "Epoch",
            "Train Loss",
            "Validation Loss",
            "Validation Macro-F1"
        ])

        for epoch in range(len(train_losses)):

            writer.writerow([
                epoch + 1,
                train_losses[epoch],
                val_losses[epoch],
                val_f1_scores[epoch]
            ])


# ==========================================================
# Save Training Summary
# ==========================================================

def save_training_summary(
    model_name: str,
    epochs_head: int,
    epochs_finetune: int,
    lr_head: float,
    lr_finetune: float,
    weight_decay: float,
    best_epoch: int,
    best_f1: float,
    training_time: float,
    output_dir: Path
):

    summary_path = output_dir / f"{model_name}_training_summary.txt"

    with open(summary_path, "w") as file:

        file.write("=" * 60 + "\n")
        file.write("TRANSFER LEARNING TRAINING SUMMARY\n")
        file.write("=" * 60 + "\n\n")

        file.write(f"Model                 : {model_name}\n")
        file.write(f"Head Epochs           : {epochs_head}\n")
        file.write(f"Fine-tune Epochs      : {epochs_finetune}\n")
        file.write(f"Learning Rate (Head)  : {lr_head}\n")
        file.write(f"Learning Rate (FT)    : {lr_finetune}\n")
        file.write(f"Weight Decay          : {weight_decay}\n\n")

        file.write(f"Best Validation F1    : {best_f1:.4f}\n")
        file.write(f"Best Epoch            : {best_epoch}\n")
        file.write(f"Training Time (mins)  : {training_time:.2f}\n")


# ==========================================================
# Save Checkpoint
# ==========================================================

def save_checkpoint(
    save_path,
    epoch,
    model,
    optimizer,
    best_f1
):

    checkpoint = {

        "epoch": epoch,

        "best_f1": best_f1,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict()

    }

    torch.save(
        checkpoint,
        save_path
    )


# ==========================================================
# Load Checkpoint
# ==========================================================

def load_checkpoint(
    model,
    checkpoint_path,
    device
):

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        best_f1 = checkpoint.get(
            "best_f1",
            0.0
        )

        best_epoch = checkpoint.get(
            "epoch",
            0
        )

    else:

        # Backward compatibility
        model.load_state_dict(
            checkpoint
        )

        best_f1 = None
        best_epoch = None

    return model, best_f1, best_epoch


# ==========================================================
# Early Stopping
# ==========================================================

class EarlyStopping:

    def __init__(
        self,
        patience=5,
        min_delta=1e-4
    ):

        self.patience = patience

        self.min_delta = min_delta

        self.best_score = -1

        self.counter = 0

        self.should_stop = False

    def __call__(self, score):

        if score > self.best_score + self.min_delta:

            self.best_score = score

            self.counter = 0

        else:

            self.counter += 1

            print(
                f"EarlyStopping "
                f"({self.counter}/{self.patience})"
            )

            if self.counter >= self.patience:

                self.should_stop = True


# ==========================================================
# Print Epoch Result
# ==========================================================

def print_epoch_result(
    phase,
    epoch,
    train_loss,
    val_loss,
    val_f1
):

    print(
        f"[{phase}] "
        f"Epoch {epoch:02d} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Macro-F1: {val_f1:.4f}"
    )

# ==========================================================
# Main Training Function
# ==========================================================

def train_model(
    model,
    train_loader,
    val_loader,
    device,
    epochs_head,
    epochs_finetune,
    lr_head,
    lr_finetune,
    weight_decay,
    save_path,
    model_name,
    patience=5
):

    output_dir = create_output_directory()

    criterion = nn.CrossEntropyLoss(
        label_smoothing=0.1
    )

    train_losses = []
    val_losses = []
    val_f1_scores = []

    best_f1 = 0.0
    best_epoch = 0

    start_time = time.time()

    # ======================================================
    # Phase 1 : Train Classification Head
    # ======================================================

    print("\n" + "=" * 60)
    print("PHASE 1 : TRAINING CLASSIFIER HEAD")
    print("=" * 60)

    optimizer = torch.optim.AdamW(
        get_head_parameters(model),
        lr=lr_head,
        weight_decay=weight_decay
    )

    epoch_number = 0

    for epoch in range(epochs_head):

        epoch_number += 1

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device
        )

        val_loss, val_f1 = validate(
            model,
            val_loader,
            criterion,
            device
        )

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_f1_scores.append(val_f1)

        print_epoch_result(
            "HEAD",
            epoch_number,
            train_loss,
            val_loss,
            val_f1
        )

        if val_f1 > best_f1:

            best_f1 = val_f1
            best_epoch = epoch_number

            save_checkpoint(
                save_path,
                epoch_number,
                model,
                optimizer,
                best_f1
            )

            print("✓ Best model updated.")

    # ======================================================
    # Phase 2 : Fine-tuning
    # ======================================================

    print("\n" + "=" * 60)
    print("PHASE 2 : FINE-TUNING ENTIRE NETWORK")
    print("=" * 60)

    for parameter in model.parameters():
        parameter.requires_grad = True

    optimizer = torch.optim.AdamW(
        filter(lambda parameter: parameter.requires_grad, model.parameters()),
        lr=lr_finetune,
        weight_decay=weight_decay
    )

    early_stopping = EarlyStopping(
        patience=patience
    )

    for epoch in range(epochs_finetune):

        epoch_number += 1

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device
        )

        val_loss, val_f1 = validate(
            model,
            val_loader,
            criterion,
            device
        )

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_f1_scores.append(val_f1)

        print_epoch_result(
            "FINETUNE",
            epoch_number,
            train_loss,
            val_loss,
            val_f1
        )

        if val_f1 > best_f1:

            best_f1 = val_f1
            best_epoch = epoch_number

            save_checkpoint(
                save_path,
                epoch_number,
                model,
                optimizer,
                best_f1
            )

            print("✓ Best model updated.")

        early_stopping(val_f1)

        if early_stopping.should_stop:

            print("\nEarly stopping triggered.")
            break

    # ======================================================
    # Training Complete
    # ======================================================

    total_time = (time.time() - start_time) / 60

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)

    print(f"Best Validation Macro-F1 : {best_f1:.4f}")
    print(f"Best Epoch               : {best_epoch}")
    print(f"Training Time            : {total_time:.2f} minutes")

    # ======================================================
    # Save Outputs
    # ======================================================

    save_learning_curves(
        train_losses,
        val_losses,
        val_f1_scores,
        model_name,
        output_dir
    )

    save_history_csv(
        train_losses,
        val_losses,
        val_f1_scores,
        model_name,
        output_dir
    )

    save_training_summary(
        model_name,
        epochs_head,
        epochs_finetune,
        lr_head,
        lr_finetune,
        weight_decay,
        best_epoch,
        best_f1,
        total_time,
        output_dir
    )

    print("\nSaved files:")

    print(f"• {model_name}_history.csv")
    print(f"• {model_name}_loss_curve.png")
    print(f"• {model_name}_f1_curve.png")
    print(f"• {model_name}_training_summary.txt")
    print(f"• {os.path.basename(save_path)}")

    return best_f1
