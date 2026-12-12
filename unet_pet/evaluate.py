import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from model import UNet
from dataset import PetSegDataset
from metrics import confusion_matrix, iou_from_cm

CLASS_NAMES = ["pet", "bg", "border"]
USE_SKIPS = False
CKPT = "checkpoints/best.pt" if USE_SKIPS else "checkpoints/noskip_best.pt"

@torch.no_grad()
def main():
    device = "cuda"
    test_set = PetSegDataset(root="dataset", split="test", train=False)
    loader = DataLoader(test_set, batch_size=8, num_workers=4)

    model = UNet(use_skip = USE_SKIPS).to(device)
    model.load_state_dict(torch.load(CKPT))
    model.eval()

    cm = torch.zeros(3, 3, dtype=torch.long, device=device)
    for imgs, masks in tqdm(loader, desc="test"):
        imgs, masks = imgs.to(device), masks.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            preds = model(imgs).argmax(dim=1)
        cm += confusion_matrix(preds, masks, 3)

    iou, miou = iou_from_cm(cm)
    acc = (cm.diag().sum() / cm.sum()).item()
    print("confusion matrix (rows = true, cols = predicted):")
    print(cm.cpu())
    for n, v in zip(CLASS_NAMES, iou.tolist()):
        print(f"{n:7s} IoU {v:.4f}")
    print(f"mIoU {miou:.4f} | pixel acc {acc:.4f}")


if __name__ == "__main__":
    main()