import torch
import torch.nn as nn

USE_SKIPS = False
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

class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_ch, out_ch)
        )

    def forward(self, x):
            return self.block(x)

class Up(nn.Module):
    def __init__(self, in_ch, out_ch, use_skip = True):
        super().__init__()
        self.use_skip = use_skip
        self.up = nn.ConvTranspose2d(in_ch, in_ch//2, kernel_size=2, stride=2)
        conv_in = in_ch if use_skip else in_ch // 2             # in_ch//2 + in_ch//2 = in_ch (one from upsampled, one from skip connection)
        self.conv = DoubleConv(conv_in, out_ch)                   

    def forward(self, x, skip):
        x = self.up(x)
        if self.use_skip:                                        # concat only when skips are on
            x = torch.cat([skip, x], dim=1)
        return self.conv(x)              

class OutConv(nn.Module):
    def __init__(self, in_ch, n_classes):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, n_classes, kernel_size=1)

    def forward(self, x):
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, in_ch = 3, n_classes = 3, use_skip = True):
        super().__init__()
        self.inc = DoubleConv(in_ch, 64)

        self.down1 = Down(64,128)
        self.down2 = Down(128,256)
        self.down3 = Down(256,512)
        self.down4 = Down(512,1024)

        self.up1 = Up(1024,512, use_skip=use_skip)
        self.up2 = Up(512,256, use_skip=use_skip)
        self.up3 = Up(256,128, use_skip=use_skip)
        self.up4 = Up(128,64, use_skip=use_skip)

        self.outc = OutConv(64, n_classes)

    def forward(self, x):
        x1 = self.inc(x)

        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        d4 = self.up1(x5, x4)
        d3 = self.up2(d4, x3)
        d2 = self.up3(d3, x2)
        d1 = self.up4(d2, x1)

        return self.outc(d1)

if __name__ == "__main__":
    from torchinfo import summary
    model = UNet(use_skip=USE_SKIPS)
    summary(model, input_size=(1, 3, 256, 256))