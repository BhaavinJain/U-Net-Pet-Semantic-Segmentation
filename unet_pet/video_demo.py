import cv2 as cv
import numpy as np
import torch
from PIL import Image

from model import UNet

VIDEO_IN = "videos/pet_clip.mp4"
GIF_OUT = "assets/demo.gif"
SIZE = 256
EVERY_N = 2
MAX_FRAMES = 120
OUT_SIZE = 320

COLORS = np.array([[0, 0, 255], [0, 0, 0], [255, 0, 0]], dtype=np.uint8)


@torch.no_grad()
def main():
    device = "cuda"
    model = UNet().to(device)
    model.load_state_dict(torch.load("checkpoints/best.pt"))
    model.eval()

    cap = cv.VideoCapture(VIDEO_IN)
    if not cap.isOpened():
        raise FileNotFoundError(f"could not open {VIDEO_IN}")
    fps = cap.get(cv.CAP_PROP_FPS) or 30

    frames = []
    i = 0
    while len(frames) < MAX_FRAMES:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        if i % EVERY_N:
            continue

        rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)

        side = min(rgb.shape[0], rgb.shape[1])
        top = (rgb.shape[0] - side) // 2
        left = (rgb.shape[1] - side) // 2
        rgb = rgb[top:top + side, left:left + side]
        h, w = rgb.shape[:2]

        x = cv.resize(rgb, (SIZE, SIZE), interpolation=cv.INTER_LINEAR)
        x = torch.from_numpy(x).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
        pred = model(x).argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
        pred = cv.resize(pred, (w, h), interpolation=cv.INTER_NEAREST)

        overlay = rgb.copy()
        for cls in (0, 2):
            m = pred == cls
            overlay[m] = (0.5 * rgb[m] + 0.5 * COLORS[cls]).astype(np.uint8)

        overlay = cv.resize(overlay, (OUT_SIZE, OUT_SIZE), interpolation=cv.INTER_AREA)
        frames.append(Image.fromarray(overlay))

    cap.release()

    if not frames:
        raise RuntimeError("no frames were read from the video")

    duration_ms = int(1000 * EVERY_N / fps)
    frames[0].save(GIF_OUT, save_all=True, append_images=frames[1:],
                   duration=duration_ms, loop=0)
    print(f"saved {len(frames)} frames to {GIF_OUT}")


if __name__ == "__main__":
    main()