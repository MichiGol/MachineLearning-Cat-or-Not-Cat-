import argparse
import os
import random
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import datasets, transforms


CAT_CLASS_INDEX = 3  # CIFAR-10 class order: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck


class BinaryCIFAR10(Dataset):
    def __init__(self, base_ds):
        self.base = base_ds

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, y = self.base[idx]
        y_bin = 1.0 if int(y) == CAT_CLASS_INDEX else 0.0
        return x, torch.tensor([y_bin], dtype=torch.float32)  # shape [1]


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),  # 16x16
            nn.Dropout(0.10),

            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),  # 8x8
            nn.Dropout(0.15),

            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),  # 4x4
            nn.Dropout(0.20),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256), nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(256, 1),  # single logit
        )

    def forward(self, x):
        return self.head(self.features(x))


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total = 0
    correct = 0
    tp = fp = fn = 0

    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)  # [B,1]
        logits = model(xb)
        probs = torch.sigmoid(logits)
        pred = (probs >= 0.5).float()

        total += yb.size(0)
        correct += (pred == yb).sum().item()

        tp += ((pred == 1) & (yb == 1)).sum().item()
        fp += ((pred == 1) & (yb == 0)).sum().item()
        fn += ((pred == 0) & (yb == 1)).sum().item()

    acc = correct / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return acc, precision, recall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="cifar_cat_model.pt")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num_workers", type=int, default=0)  # Windows-safe
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])

    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])

    base_train = datasets.CIFAR10(root="data", train=True, download=True, transform=train_tf)
    base_test = datasets.CIFAR10(root="data", train=False, download=True, transform=test_tf)

    full_train = BinaryCIFAR10(base_train)
    test_ds = BinaryCIFAR10(base_test)

    val_size = 5000
    train_size = len(full_train) - val_size
    train_ds, val_ds = random_split(full_train, [train_size, val_size], generator=torch.Generator().manual_seed(args.seed))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = SmallCNN().to(device)

    # CIFAR-10 has fewer cats than not-cats (class imbalance). This helps.
    pos_weight = torch.tensor([9.0], device=device)  # rough: ~1/10 are cats
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.5)

    best_val_acc = -1.0

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        seen = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()

            running_loss += loss.item() * xb.size(0)
            seen += xb.size(0)

        sched.step()

        train_loss = running_loss / seen
        val_acc, val_prec, val_rec = evaluate(model, val_loader, device)
        print(f"Epoch {epoch+1}/{args.epochs} | loss={train_loss:.4f} | val_acc={val_acc:.4f} | val_prec={val_prec:.4f} | val_rec={val_rec:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "normalize_mean": (0.4914, 0.4822, 0.4465),
                    "normalize_std": (0.2470, 0.2435, 0.2616),
                },
                args.out
            )
            print("Saved best:", args.out)

    ckpt = torch.load(args.out, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    test_acc, test_prec, test_rec = evaluate(model, test_loader, device)
    print(f"Test | acc={test_acc:.4f} | precision={test_prec:.4f} | recall={test_rec:.4f}")


if __name__ == "__main__":
    main()
