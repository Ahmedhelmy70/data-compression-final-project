import os
import numpy as np
from PIL import Image

from encoder import encode_image
from decoder import decode_image


image_path = r"C:\Users\bedo2\OneDrive\Documents\GitHub\data-compression-final-project\dataset_ready\img_01.png"

compressed_path = "test_compressed.bin"


# 1. Load the original grayscale image
img = np.array(Image.open(image_path), dtype=np.uint8)

print("Original image shape:", img.shape)


# 2. Compress the image
bits_on_disk = encode_image(img, compressed_path, 8)

print("Compressed file created:", compressed_path)
print("Compressed size:", bits_on_disk, "bits")


# 3. Decode the image using ONLY the compressed file
reconstructed = decode_image(compressed_path)

print("Reconstructed image shape:", reconstructed.shape)


# 4. Check that the dimensions are the same
print("Same dimensions:", img.shape == reconstructed.shape)


# 5. Calculate a simple difference
difference = np.abs(img.astype(int) - reconstructed.astype(int))

print("Maximum pixel difference:", difference.max())
print("Average pixel difference:", difference.mean())


# 6. Save the reconstructed image so we can look at it
Image.fromarray(reconstructed).save("reconstructed_test.png")

print("Reconstructed image saved as reconstructed_test.png")