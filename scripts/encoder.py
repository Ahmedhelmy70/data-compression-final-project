"""Problem 1: predictive coding + Exp-Golomb (Person 2: encoder)."""
import numpy as np
from file_handling import write_bits

PROBLEM = 1
DATA = "photos"
SETTINGS = [2, 4, 8, 16, 32, 64]   # quantizer step sizes (1 = lossless)


def quantize(d, step):
    """Midtread quantizer index: floor(d / step + 0.5). Scalars or arrays."""
    return np.floor(np.asarray(d) / step + 0.5).astype(np.int64)


def to_unsigned(q):
    """0, -1, 1, -2, 2 ...  ->  0, 1, 2, 3, 4 ..."""
    q = np.asarray(q, dtype=np.int64)
    return np.where(q >= 0, 2 * q, -2 * q - 1)


def exp_golomb_encode(n, k):
    """Order-k Exp-Golomb code of n >= 0, as a '0'/'1' string."""
    binary = format(int(n) + (1 << k), "b")
    return "0" * (len(binary) - 1 - k) + binary


def dpcm_encode(img, step):
    """Return (q, recon). Predictions use reconstructed pixels only."""
    height, width = img.shape
    pixels = img.tolist()                      # plain ints: no uint8 overflow
    q = [[0] * width for _ in range(height)]
    recon = [[0] * width for _ in range(height)]
    for r in range(height):
        for c in range(width):
            if c > 0:
                pred = recon[r][c - 1]         # left
            elif r > 0:
                pred = recon[r - 1][c]         # above (first column)
            else:
                pred = 128                     # very first pixel
            d = pixels[r][c] - pred
            index = (2 * d + step) // (2 * step)   # same as quantize(), faster
            q[r][c] = index
            recon[r][c] = min(255, max(0, pred + index * step))
    return np.array(q, dtype=np.int64), np.array(recon, dtype=np.uint8)


def encode_image(img, path, setting):
    """File: height(16) | width(16) | step(8) | k(2) | codes in reading order."""
    height, width = img.shape
    step = int(setting)
    assert 1 <= step <= 255 and height < 65536 and width < 65536

    q, _ = dpcm_encode(img, step)
    values = to_unsigned(q).ravel()

    # try k = 0..3 and keep the one that gives the fewest bits
    symbols, counts = np.unique(values, return_counts=True)

    def size(k):
        return sum(len(exp_golomb_encode(s, k)) * int(c)
                   for s, c in zip(symbols, counts))

    best_k = min(range(4), key=size)
    table = {int(s): exp_golomb_encode(s, best_k) for s in symbols}

    header = (format(height, "016b") + format(width, "016b")
              + format(step, "08b") + format(best_k, "02b"))
    body = "".join(table[v] for v in values.tolist())
    return write_bits(header + body, path)     # write_bits comes from Person 4
