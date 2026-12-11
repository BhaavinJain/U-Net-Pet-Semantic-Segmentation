import torch 
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import PetSegDataset
from model import UNet


def main():
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    
    dataset = PetSegDataset(root = "dataset", split = "trainval", train = True)
    loader = DataLoader(dataset, batch_size=8, shuffle=True)

    imgs, masks = next(iter(loader))
    imgs, masks = imgs.to(device), masks.to(device)
    print("batch:", imgs.shape, masks.shape)

    model = UNet().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    model.train()
    for step in range(201):
        logits = model(imgs)
        loss = loss_fn(logits, masks)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 20 == 0:
            acc = (logits.argmax(dim=1) == masks).float().mean().item()
            print(f"step {step:3d} | loss {loss.item():.4f} | pixel acc {acc:.3f}")

if __name__ == "__main__":
    main()