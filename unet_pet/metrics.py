import torch


def confusion_matrix(preds, targets, num_classes=3):
    k = targets * num_classes + preds
    return torch.bincount(k.flatten(), minlength=num_classes ** 2).reshape(num_classes, num_classes)


def iou_from_cm(cm):
    tp = cm.diag().float()
    fp = cm.sum(dim=0).float() - tp
    fn = cm.sum(dim=1).float() - tp
    iou = tp / (tp + fp + fn).clamp(min=1)
    return iou, iou.mean().item()


if __name__ == "__main__":
    cm = torch.tensor([[50, 5, 5], [3, 80, 7], [6, 4, 10]])
    iou, miou = iou_from_cm(cm)
    print("per-class IoU:", iou, "mIoU:", miou)

    preds = torch.tensor([0, 1, 2, 2])
    targets = torch.tensor([0, 1, 1, 2])
    print(confusion_matrix(preds, targets))