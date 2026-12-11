import torch
import matplotlib.pyplot as plt

h = torch.load("checkpoints/history.pt")
epochs = range(1, len(h["train_loss"]) + 1)
best = max(range(len(h["val_miou"])), key=lambda i: h["val_miou"][i])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(epochs, h["train_loss"], label="train")
ax1.plot(epochs, h["val_loss"], label="val")
ax1.set_xlabel("epoch")
ax1.set_ylabel("loss (CE + Dice)")
ax1.legend()

ax2.plot(epochs, h["val_miou"])
ax2.scatter(best + 1, h["val_miou"][best], color="red", zorder=3,
            label=f"best: epoch {best + 1}, mIoU {h['val_miou'][best]:.4f}")
ax2.set_xlabel("epoch")
ax2.set_ylabel("val mIoU")
ax2.legend()

plt.tight_layout()
plt.savefig("assets/curves.png", dpi=150)
plt.show()