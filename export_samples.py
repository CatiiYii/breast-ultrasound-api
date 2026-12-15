"""Save a few BreastMNIST test images as PNG files in samples/ for trying the API."""
from pathlib import Path

from medmnist import BreastMNIST

from model_def import CLASSES, IMG_SIZE

out = Path("samples")
out.mkdir(exist_ok=True)
ds = BreastMNIST(split="test", download=True, size=IMG_SIZE, root="data")

saved = {0: 0, 1: 0}
for i in range(len(ds)):
    img, label = ds[i]
    label = int(label[0])
    if saved[label] < 3:
        path = out / f"test_{i:03d}_{CLASSES[label]}.png"
        img.save(path)
        saved[label] += 1
        print("saved", path)
    if all(n == 3 for n in saved.values()):
        break
