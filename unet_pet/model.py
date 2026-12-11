import torch
import torch.nn as nn
from torchinfo import summary

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block= nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size = 3, padding = 1, bias = False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace = True),

            nn.Conv2d(out_ch, out_ch, kernel_size = 3, padding = 1, bias = False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace = True),
        )

    def forward(self, x):
        return self.block(x)

if __name__ == "__main__":
    model = DoubleConv(3,64)
    x = torch.randn(1, 3, 256, 256)
    print(y.shape)
    summary(model, input_size=(1, 3, 256, 256))