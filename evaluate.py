import torch
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

def final_evaluation(model, test_loader, class_names, device):
    model.eval()
    preds, targets = [], []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            preds.extend(outputs.argmax(1).cpu().numpy())
            targets.extend(labels.numpy())

    print("\nTEST SET PERFORMANCE\n")
    print(classification_report(targets, preds, target_names=class_names))

    cm = confusion_matrix(targets, preds)
    plt.figure(figsize=(12,10))
    sns.heatmap(cm, cmap="Blues", xticklabels=False, yticklabels=False)
    plt.title("Animals Dataset – Confusion Matrix")
    plt.savefig("outputs/confusion_matrix.png")
    plt.show()