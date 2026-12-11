import os
import time 
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from model import UNet
from dataset import PetSegDataset
from metrics import confusion_matrix, iou_from_cm

EPOCHS = 3
BATCH_SIZE = 8
LR = 1e-3
NUM_CLASSES = 3
CLASS_NAMES = ["pet", "bg", "border"]

def train_one_epoch(model, loader, loss_fn, optimizer, device, epoch):
    model.train()
    total = 0.0
    pbar = tqdm(loader, desc=f"epoch {epoch} train", leave=True)

    for imgs, masks in pbar:
        imgs, masks = imgs.to(device), masks.to(device)
        logits = model(imgs)
        loss = loss_fn(logits, masks)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()       # Average loss per epoch
    return total / len(loader)

@torch.no_grad()
def evaluate(model, loader, loss_fn, device, epoch):
    model.eval()
    total = 0.0
    cm = torch.zeros(3, 3, dtype=torch.long, device=device)
    for imgs, masks in tqdm(loader, desc=f"epoch {epoch} val", leave=True):
        imgs, masks = imgs.to(device), masks.to(device)
        logits = model(imgs)
        loss = loss_fn(logits, masks)
        total += loss.item()
        preds = logits.argmax(dim=1)
        cm += confusion_matrix(preds, masks, NUM_CLASSES)
    iou, miou = iou_from_cm(cm)
    return total / len(loader), iou, miou

def main():
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    torch.manual_seed(42)

    train_full = PetSegDataset(root="dataset", split="trainval", train=True)
    val_full = PetSegDataset(root="dataset", split="trainval", train=False)

    g = torch.Generator().manual_seed(42)                                # A random number generator with a fixed starting point (seed 42)
    perm = torch.randperm(len(train_full), generator=g).tolist()      # A random permutation of the indices of the training dataset
    n_val = int(0.1 * len(perm))                                       # The number of validation samples (10% of the training dataset)

    train_set = Subset(train_full, perm[n_val:])    # The training set is the remaining 90% of the training dataset after reserving 10% for validation
    val_set = Subset(val_full, perm[:n_val])        # The validation set is the first 10% of the training dataset

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)

    model = UNet(in_ch=3, n_classes=NUM_CLASSES).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    best_miou = 0.0
    history = {"train_loss": [], "val_loss": [], "val_miou": []}

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device, epoch)
        val_loss, iou, miou = evaluate(model, val_loader, loss_fn, device, epoch)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_miou"].append(miou)

        per_class = " ".join(f"{n} {v:.3f}" for n, v in zip(CLASS_NAMES, iou.tolist()))
        print(f"epoch {epoch:2d} | train {train_loss:.4f} | val {val_loss:.4f} | "
              f"mIoU {miou:.4f} | {per_class} | {time.time() - t0:.0f}s")

        if miou > best_miou:
            best_miou = miou
            torch.save(model.state_dict(), "checkpoints/best.pt")
            print(f"  saved new best (mIoU {miou:.4f})")

    torch.save(history, "checkpoints/history.pt")


if __name__ == "__main__":
    main()