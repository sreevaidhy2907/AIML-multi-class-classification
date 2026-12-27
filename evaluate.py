import csv
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
import torch


from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from config import OUTPUT_DIR
from config import DATASET


def final_evaluation(
    model,
    test_loader,
    class_names,
    device,
    model_name,
):
    """
    Evaluate a trained model on the test set.

    Saves:
        - Classification Report (.txt)
        - Confusion Matrix (.png)
        - Metrics (.csv)

    Returns:
        accuracy, macro_f1, weighted_f1
    """

    model.eval()

    preds = []
    targets = []

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            preds.extend(predictions.cpu().numpy())
            targets.extend(labels.numpy())

    ###########################################################
    # Metrics
    ###########################################################

    accuracy = accuracy_score(targets, preds)

    macro_f1 = f1_score(
        targets,
        preds,
        average="macro"
    )

    weighted_f1 = f1_score(
        targets,
        preds,
        average="weighted"
    )

    report = classification_report(
        targets,
        preds,
        target_names=class_names,
        digits=4
    )

    ###########################################################
    # Print Results
    ###########################################################

    print("\n" + "=" * 60)
    print("FINAL TEST PERFORMANCE")
    print("=" * 60)

    print(f"Accuracy      : {accuracy * 100:.2f}%")
    print(f"Macro F1      : {macro_f1:.4f}")
    print(f"Weighted F1   : {weighted_f1:.4f}")

    print("\nClassification Report\n")
    print(report)

    ###########################################################
    # Output Directory
    ###########################################################

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    ###########################################################
    # Save Classification Report
    ###########################################################

    report_path = output_dir / f"{model_name}_classification_report.txt"

    with open(report_path, "w") as f:

        f.write("FINAL TEST PERFORMANCE\n\n")

        f.write(f"Accuracy      : {accuracy * 100:.2f}%\n")
        f.write(f"Macro F1      : {macro_f1:.4f}\n")
        f.write(f"Weighted F1   : {weighted_f1:.4f}\n\n")

        f.write(report)

    ###########################################################
    # Save Metrics CSV
    ###########################################################

    metrics_path = output_dir / "metrics.csv"

    file_exists = metrics_path.exists()

    with open(metrics_path, "a", newline="") as f:

        writer = csv.writer(f)

        if not file_exists:
            writer.writerow([
                "Dataset",
                "Model",
                "Accuracy",
                "Macro_F1",
                "Weighted_F1"
            ])

        writer.writerow([
            DATASET,
            model_name,
            round(accuracy, 4),
            round(macro_f1, 4),
            round(weighted_f1, 4)
        ])

    ###########################################################
    # Confusion Matrix
    ###########################################################

    cm = confusion_matrix(targets, preds)

    plt.figure(figsize=(12, 10))

    show_labels = len(class_names) <= 20

    sns.heatmap(
        cm,
        cmap="Blues",
        annot=False,
        fmt="d",
        xticklabels=class_names if show_labels else False,
        yticklabels=class_names if show_labels else False,
    )

    plt.title(f"{model_name} Confusion Matrix")

    plt.xlabel("Predicted Label")

    plt.ylabel("True Label")

    plt.tight_layout()

    plt.savefig(
        output_dir / f"{model_name}_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    ###########################################################
    # Finished
    ###########################################################

    print(f"\nResults saved to:\n{output_dir}")

    return accuracy, macro_f1, weighted_f1
