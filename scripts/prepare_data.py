import os
import csv
from PIL import Image, ImageOps

RAW = "raw_dataset"
OUT = "dataset_ready"
MAX_SIDE = 512

os.makedirs(OUT, exist_ok=True)

files = sorted(f for f in os.listdir(RAW)
               if f.lower().endswith((".jpg", ".jpeg", ".png")))

rows = []
for i, name in enumerate(files, start=1):
    img = Image.open(os.path.join(RAW, name))
    img = ImageOps.exif_transpose(img)
    img = img.convert("L")

    w, h = img.size
    scale = MAX_SIDE / max(w, h)
    if scale < 1:
        img = img.resize((round(w * scale), round(h * scale)), Image.LANCZOS)

    out_name = f"img_{i:02d}.png"
    img.save(os.path.join(OUT, out_name))
    rows.append([out_name, name, img.size[0], img.size[1]])
    print(out_name, "<-", name, img.size)

with open("labels.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["file", "original", "width", "height", "type"])
    for r in rows:
        writer.writerow(r + [""])

print("Done:", len(rows), "images")