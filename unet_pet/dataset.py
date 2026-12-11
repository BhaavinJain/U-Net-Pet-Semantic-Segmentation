import random
import torch
import torchvision
from torch.utils.data import Dataset
import numpy as np
import cv2 as cv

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