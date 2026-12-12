# U-Net from Scratch: Semantic Segmentation on Oxford-IIIT Pet

PyTorch implementation of U-Net (Ronneberger et al., 2015), built and trained from scratch — no pretrained weights, no segmentation libraries. Includes a hand-written training loop, metrics computed from a confusion matrix, and an ablation of the skip connections.

![demo](assets/demo.gif)

*Demo video: ArtHouse Studio via Pexels. Blue = pet, red = border, background left unchanged.*

## Results (test set, 3,669 images)

| Class | IoU |
|---|---|
| Pet | 0.830 |
| Background | 0.908 |
| Border | 0.545 |
| **mIoU** | **0.761** |
| Pixel accuracy | 0.910 |

Pixel accuracy (0.91) is much higher than mIoU (0.76) because background covers most pixels; mIoU weights each class equally, so the hard border class pulls it down.

## Ablation: are skip connections worth it?

Same data, split, epochs, optimiser, schedule, loss and seed — only the skip connections removed.

| Model | Params | Pet | Background | Border | mIoU |
|---|---|---|---|---|---|
| U-Net (with skips) | 31.0M | 0.830 | 0.908 | **0.545** | **0.761** |
| No skips | 27.9M | 0.822 | 0.904 | 0.520 | 0.748 |
| Difference | −3.1M | −0.008 | −0.004 | −0.025 | −0.012 |

![mIoU skips vs no skips](assets/miou_skip_vs_noskip.png)

![per-class IoU](assets/per_class_iou.png)

![skip vs no skip predictions](assets/skip_vs_noskip.png)

**Analysis**

Skip connections pass the encoder's full-resolution feature maps directly to the decoder. The deep path knows *what* is in the image but has lost *where* exactly it is, because every max-pool discards position within its window; the skips give that positional detail back at each resolution.

The final result supports this. With skips, test mIoU is 0.761 against 0.748 without, and the drop is concentrated in the border class (−0.025), about three times the drop for pet (−0.008) and six times that for background (−0.004). Border is the thinnest class and depends most on exact pixel positions, so it loses the most when positional detail is removed. A plain loss of capacity (the no-skip model has 10% fewer parameters) would be expected to hurt all classes more evenly.

The larger effect is on learning speed. Without skips, border IoU stayed at 0.000 for the first two epochs, while the full U-Net had already reached 0.183 and 0.243. The mIoU gap peaked at 0.129 at epoch 3 and narrowed to 0.012 by epoch 30. The no-skip model catches up because its up-convolutions are learned and its 1024-channel bottleneck can encode some position information in its channels; because most pets are large, smooth shapes at 256×256; and because the hand-drawn labels are themselves imprecise at the edges, which limits how much sharper predictions can gain. mIoU is also dominated by interior pixels, so it under-measures edge quality.

The comparison figure shows where the remaining difference lies: on thin parts and small pets (paws, legs, the Yorkie's outline)