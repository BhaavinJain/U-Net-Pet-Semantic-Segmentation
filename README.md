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

The comparison figure shows where the remaining difference lies: on thin parts and small pets (paws, legs, the Yorkie's outline) the no-skip predictions are blobbier, while on large smooth shapes (the Shiba's face) the two models are nearly identical. Each model was trained once, so the exact size of the gap is uncertain; the same −0.012 difference appeared on both the validation and test sets.

## Training curves

![curves](assets/curves.png)

Train and validation loss fall together until about epoch 17, after which the gap widens slightly — the start of overfitting. Validation loss flattens rather than rising, and mIoU keeps improving slowly as the cosine schedule lowers the learning rate, so the best checkpoint is the final epoch.

## Failure cases

**1. Border width mismatch.** Of 29.5M true border pixels in the test set, the model labels 19.7M correctly (67%), with the errors split almost evenly: 4.6M predicted as pet and 5.2M as background. The model predicts a band of roughly uniform width, while the annotated band varies a lot between images (visible in the dataset samples). Errors on both sides of the band mean the band is in the right place but the wrong width — partly a model error, partly inconsistency in the labels.

**2. False border inside the pet.** In the comparison figure (first row), the full U-Net predicts small border regions inside the dog's face around the mouth and tongue. The high-resolution features delivered by the skips respond to any strong edge, and an internal edge like tongue against fur can be mistaken for the animal's outline.

**3. Dark regions and multiple pets.** In the demo video, part of the dark brown dog's lowered head is missed: dark fur in shadow against a dark rug gives little contrast to work with. Both dogs also merge into a single pet region with no border between them. This is expected — semantic segmentation assigns classes, not identities, and every training image contains one pet, so the model never learned a pet-against-pet edge. Separating individual animals would need instance segmentation.

## What I implemented

- U-Net architecture (`DoubleConv`, `Down`, `Up`, `OutConv`), shape-tested block by block
- Dataset class with joint image–mask transforms (nearest-neighbour mask resizing, synchronised flips, trimap remapping)
- Training loop with mixed precision (AMP), cosine LR schedule and best-checkpoint saving by validation mIoU
- Combined cross-entropy + soft Dice loss
- Confusion-matrix metrics: per-class IoU and mIoU
- Overfit-one-batch sanity check before full training
- Skip-connection ablation
- Video inference with mask overlay exported as a GIF

## Training setup

| | |
|---|---|
| Data | Oxford-IIIT Pet, 3 classes (pet / background / border) |
| Split | 3,312 train / 368 val (10% of trainval, fixed seed) / 3,669 test |
| Input size | 256 × 256 |
| Batch size | 8 |
| Optimiser | AdamW, lr 1e-3, weight decay 0.01 (PyTorch default)] |
| Schedule | Cosine annealing over 30 epochs |
| Loss | Cross-entropy + soft Dice |
| Precision | Mixed (fp16 autocast + GradScaler) |
| Hardware | RTX 4060 Laptop GPU (8 GB), ~77 s/epoch, ~40 min total |

## Limitations and future work

- Single training run per model — differences of ~0.01 mIoU are within plausible run-to-run variation
- Only horizontal flips as augmentation; mild overfitting appears after ~epoch 17
- Scale and viewpoint domain shift: every training image shows one large pet, and on a clip of medium-sized dogs filmed from standing height in harsh sunlight the model detected no pet pixels
- Region IoU is dominated by interior pixels; a boundary metric would measure edge quality more directly
- Video frames are segmented independently (no temporal smoothing)
- Next: stronger augmentation (scale, rotation, colour jitter), a pretrained-encoder comparison, multiple seeds

## How to run

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

python unet_pet/model.py           # shape test
python unet_pet/train.py           # trains, saves checkpoints/best.pt
python unet_pet/evaluate.py        # test-set metrics
python unet_pet/compare.py         # skip vs no-skip figure
python unet_pet/plot_curves.py     # training curves
python unet_pet/plot_per_class.py  # per-class IoU figures
python unet_pet/video_demo.py      # GIF from videos/pet_clip.mp4
```

The dataset downloads automatically on first run. Per-class validation IoU for both runs is in `logs/per_class_iou.csv`.

## References

- O. Ronneberger, P. Fischer, T. Brox. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI 2015. [arXiv:1505.04597](https://arxiv.org/abs/1505.04597)
- O. M. Parkhi, A. Vedaldi, A. Zisserman, C. V. Jawahar. *Cats and Dogs.* CVPR 2012 (Oxford-IIIT Pet dataset)
