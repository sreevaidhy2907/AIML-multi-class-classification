import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

def get_transforms(train=True):
    if train:
        return transforms.Compose([
            transforms.Resize(256),
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

def get_dataloaders(data_dir, batch_size, num_workers):
    full_dataset = datasets.ImageFolder(
        data_dir, transform=get_transforms(train=True)
    )

    n = len(full_dataset)
    train_len = int(0.7 * n)
    val_len = int(0.15 * n)
    test_len = n - train_len - val_len

    train_ds, val_ds, test_ds = random_split(
        full_dataset,
        [train_len, val_len, test_len],
        generator=torch.Generator().manual_seed(42)
    )

    val_ds.dataset.transform = get_transforms(False)
    test_ds.dataset.transform = get_transforms(False)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )

    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers
    )

    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers
    )

    return train_loader, val_loader, test_loader, full_dataset.classes
