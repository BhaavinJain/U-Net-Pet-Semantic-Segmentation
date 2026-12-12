import random
import torch
import matplotlib.pyplot as plt

from model import UNet
from dataset import PetSegDataset

N = 4


@torch.no_grad()
def main():
    device = "cuda"
    test_set = PetSegDataset(root="dataset", split="test", train=False)

    skip = UNet(use_skip=True).to(device)
    skip.load_state_dict(torch.load("checkpoints/best.pt"))
    noskip = UNet(use_skip=False).to(device)
    noskip.load_state_dict(torch.load("checkpoints/noskip_best.pt"))
    skip.eval()
    noskip.eval()

    random.seed(0)
    indices = random.sample(range(len(test_set)), N)
    titles = ["image", "ground truth", "with skips", "no skips"]
    fig, axes = plt.subplots(N, 4, figsize=(14, 3.5 * N))

    for row, idx in enumerate(indices):
        img, mask = test_set[idx]
        x = img.unsqueeze(0).to(device)
        pred_s = skip(x).argmax(dim=1)[0].cpu()
        pred_n = noskip(x).argmax(dim=1)[0].cpu()

        panels = [img.permute(1, 2, 0).numpy(), mask.numpy(), pred_s.numpy(), pred_n.numpy()]
        for col, panel in enumerate(panels):
            ax = axes[row, col]
            if col == 0:
                ax.imshow(panel)
            else:
                ax.imshow(panel, cmap="jet", vmin=0, vmax=2)
            ax.axis("off")
            if row == 0:
                ax.set_title(titles[col])

    plt.tight_layout()
    plt.savefig("assets/skip_vs_noskip.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()