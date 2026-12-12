import csv
import matplotlib.pyplot as plt

with open("logs/per_class_iou.csv") as f:
    rows = list(csv.DictReader(f))

MODELS = [("skips", "-"), ("noskip", "--")]


def series(model, column):
    data = [r for r in rows if r["model"] == model]
    return [int(r["epoch"]) for r in data], [float(r[column]) for r in data]


# Figure 1: per-class IoU, 3 panels
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, cls in zip(axes, ["pet", "bg", "border"]):
    for model, style in MODELS:
        epochs, values = series(model, cls)
        ax.plot(epochs, values, style, label=model)
    ax.set_title(f"{cls} IoU (validation)")
    ax.set_xlabel("epoch")
    ax.legend()
axes[0].set_ylabel("IoU")
plt.tight_layout()
plt.savefig("assets/per_class_iou.png", dpi=150)

# Figure 2: mIoU, skips vs no skips
fig, ax = plt.subplots(figsize=(7, 4))
for model, style in MODELS:
    epochs, values = series(model, "miou")
    ax.plot(epochs, values, style, label=model)
ax.set_title("mIoU (validation): skips vs no skips")
ax.set_xlabel("epoch")
ax.set_ylabel("mIoU")
ax.legend()
plt.tight_layout()
plt.savefig("assets/miou_skip_vs_noskip.png", dpi=150)

plt.show()