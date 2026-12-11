from pathlib import Path
from PIL import Image

bad = []
files = sorted(Path("dataset/oxford-iiit-pet/images").glob("*.jpg"))
for f in files:
    try:
        with Image.open(f) as im:
            im.verify()
    except Exception:
        bad.append((f.name, f.stat().st_size))

print(f"{len(files)} files, {len(bad)} unreadable")
for name, size in bad[:20]:
    print(name, size, "bytes")