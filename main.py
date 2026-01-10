import torch
from config import *
from seed import set_seed
from dataset import get_dataloaders
from model import get_model
from train import train_model
from evaluate import final_evaluation

def main():
    set_seed(SEED)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    train_loader, val_loader, test_loader, classes = get_dataloaders(
        DATA_DIR, BATCH_SIZE, NUM_WORKERS
    )

    print(f"Number of classes: {len(classes)}")

    model = get_model(len(classes)).to(device)

    train_model(
        model,
        train_loader,
        val_loader,
        device,
        EPOCHS_HEAD,
        EPOCHS_FINETUNE,
        LR_HEAD,
        LR_FINETUNE,
        WEIGHT_DECAY
    )

    model.load_state_dict(torch.load("outputs/best_model.pth"))
    final_evaluation(model, test_loader, classes, device)

if __name__ == "__main__":
    main()