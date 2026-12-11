import random
import torch
import torchvision
from torch.utils.data import Dataset
import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt
import os

# pet_data = torchvision.datasets.OxfordIIITPet(root= "dataset" , download=True, target_types="segmentation")
size = 256
class PetSegDataset(Dataset):
    def __init__(self, root, split, train = True):
        super().__init__()
        self.base = torchvision.datasets.OxfordIIITPet(root= root , download=True, split = split, target_types="segmentation")
        self.train = train

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        img, mask = self.base[index]
        img = np.array(img.convert("RGB"))
        mask = np.array(mask)

        img = cv.resize(img, (size, size), interpolation=cv.INTER_LINEAR)
        mask = cv.resize(mask, (size, size), interpolation=cv.INTER_NEAREST)

        if self.train and random.random() < 0.5:
            img = cv.flip(img, 1)
            mask = cv.flip(mask, 1)

        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        mask = torch.from_numpy(mask).long() - 1
        return img, mask

if __name__ == "__main__":
    dataset = PetSegDataset(root = "dataset", split = "trainval", train = True)
    img, mask = dataset[0]
    print(f"Image shape: {img.shape}, Mask shape: {mask.shape}")
    print(f"Image dtype: {img.dtype}, Mask dtype: {mask.dtype}")
    print(f"Unique values in mask: {torch.unique(mask)}")

        # Visual Check
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    indices = random.sample(range(len(dataset)), 8)

    for ax, idx in zip(axes.flat, indices):
        img, mask = dataset[idx]
        ax.imshow(img.permute(1, 2, 0).numpy())
        ax.imshow(mask.numpy(), alpha=0.4, cmap="jet", vmin=0, vmax=2)
        ax.set_title(f"idx {idx}")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig("assets/samples.png")
    plt.show()