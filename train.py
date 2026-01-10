import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from tqdm import tqdm

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0

    for images, labels in tqdm(loader, leave=False):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)

def evaluate(model, loader, device):
    model.eval()
    preds, targets = [], []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            preds.extend(outputs.argmax(1).cpu().numpy())
            targets.extend(labels.numpy())

    return f1_score(targets, preds, average="macro")

def train_model(model, train_loader, val_loader, device,
                epochs_head, epochs_finetune,
                lr_head, lr_finetune, weight_decay):

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    optimizer = torch.optim.AdamW(
        model.fc.parameters(), lr=lr_head, weight_decay=weight_decay
    )

    best_f1 = 0

    # Phase A — train classifier head
    for epoch in range(epochs_head):
        loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        f1 = evaluate(model, val_loader, device)
        print(f"[HEAD] Epoch {epoch+1}: Loss={loss:.4f}, Macro-F1={f1:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), "outputs/best_model.pth")

    # Phase B — fine-tune entire network
    for param in model.parameters():
        param.requires_grad = True

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr_finetune, weight_decay=weight_decay
    )

    for epoch in range(epochs_finetune):
        loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        f1 = evaluate(model, val_loader, device)
        print(f"[FINETUNE] Epoch {epoch+1}: Loss={loss:.4f}, Macro-F1={f1:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), "outputs/best_model.pth")

    return best_f1