import csv
import numpy as np
from PIL import Image


def load_dataset(folder="dataset_ready", labels="labels.csv"):
    #return a list of (name, image, type) for every image
    items = []
    with open(labels, newline="") as f:
        for row in csv.DictReader(f):
            img = np.array(Image.open(f"{folder}/{row['file']}"), dtype=np.uint8)
            items.append((row["file"], img, row["type"]))
    return items


if __name__ == "__main__":
    items = load_dataset()
    counts = {}
    for name, img, t in items:
        assert img.ndim == 2, name + " is not grayscale"
        assert max(img.shape) <= 512, name + " is too big"
        assert t != "", name + " has no type"
        counts[t] = counts.get(t, 0) + 1
    print("Images:", len(items))
    print("Types:", counts)
    print("All checks passed")