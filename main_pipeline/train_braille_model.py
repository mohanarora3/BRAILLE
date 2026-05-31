
import argparse
import os
import sys

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",   default="dataset",
                        help="Root folder with one sub-folder per letter (a-z).")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch",  type=int, default=32)
    parser.add_argument("--lr",     type=float, default=1e-3)
    parser.add_argument("--out",    default="braille_model.pth")
    parser.add_argument("--img_size", type=int, default=28)
    args = parser.parse_args()

    # ── Imports ───────────────────────────────────────────────────────────────
    try:
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import DataLoader, random_split
        from torchvision import datasets, transforms
    except ImportError:
        print("Install PyTorch first:  pip install torch torchvision")
        sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Trainer] Using device: {device}")

    # ── Dataset ───────────────────────────────────────────────────────────────
    IMG = args.img_size
    tf = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((IMG, IMG)),
        transforms.RandomRotation(10),
        transforms.RandomAffine(0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])

    if not os.path.isdir(args.data):
        print(f"[Error] Dataset folder not found: {args.data}")
        sys.exit(1)

    full_ds = datasets.ImageFolder(args.data, transform=tf)
    n_classes = len(full_ds.classes)
    print(f"[Trainer] Classes found: {full_ds.classes} ({n_classes} total)")
    print(f"[Trainer] Total images : {len(full_ds)}")

    val_size   = max(1, int(0.15 * len(full_ds)))
    train_size = len(full_ds) - val_size
    train_ds, val_ds = random_split(full_ds, [train_size, val_size])

    train_dl = DataLoader(train_ds, batch_size=args.batch,
                          shuffle=True, num_workers=2)
    val_dl   = DataLoader(val_ds,   batch_size=args.batch,
                          shuffle=False, num_workers=2)

    # ── Model ─────────────────────────────────────────────────────────────────
    class BrailleCNN(nn.Module):
        def __init__(self, n_classes):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
                nn.AdaptiveAvgPool2d((4, 4)),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(128*4*4, 256), nn.ReLU(), nn.Dropout(0.4),
                nn.Linear(256, n_classes),
            )
        def forward(self, x):
            return self.classifier(self.features(x))

    model = BrailleCNN(n_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    # ── Training loop ─────────────────────────────────────────────────────────
    best_val_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        # --- Train ---
        model.train()
        train_loss, train_correct = 0.0, 0
        for imgs, labels in train_dl:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            out  = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            train_loss    += loss.item() * imgs.size(0)
            train_correct += (out.argmax(1) == labels).sum().item()

        # --- Validate ---
        model.eval()
        val_loss, val_correct = 0.0, 0
        with torch.no_grad():
            for imgs, labels in val_dl:
                imgs, labels = imgs.to(device), labels.to(device)
                out  = model(imgs)
                loss = criterion(out, labels)
                val_loss    += loss.item() * imgs.size(0)
                val_correct += (out.argmax(1) == labels).sum().item()

        scheduler.step()

        t_acc = train_correct / train_size
        v_acc = val_correct   / val_size
        print(f"Epoch {epoch:3d}/{args.epochs}  "
              f"train_loss={train_loss/train_size:.4f}  train_acc={t_acc:.3f}  "
              f"val_loss={val_loss/val_size:.4f}  val_acc={v_acc:.3f}")

        if v_acc > best_val_acc:
            best_val_acc = v_acc
            torch.save(model.state_dict(), args.out)
            print(f"  ✓ Saved best model → {args.out}  (val_acc={v_acc:.3f})")

    print(f"\nDone! Best val accuracy: {best_val_acc:.3f}")
    print(f"Model saved to: {args.out}")
    print("Now run:  python braille_realtime_tts.py")


if __name__ == "__main__":
    main()
