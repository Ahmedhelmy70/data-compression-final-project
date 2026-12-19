import numpy as np

from file_handling import write_bits, read_bits

HEADER_BITS = 16 + 16 + 3          # height, width, k


def step_for_k(k):
    """Step of the uniform quantizer for k bits per pixel."""
    return 256.0 / (2 ** k)


def uniform_quantize(img, k):
    """Midtread index of every pixel, clamped to the k-bit range 0 .. 2^k-1."""
    step = step_for_k(k)
    q = np.floor(np.asarray(img, dtype=np.float64) / step + 0.5).astype(np.int64)
    return np.clip(q, 0, 2 ** k - 1)


def uniform_dequantize(q, k):
    """Rebuild the pixels from the levels."""
    step = step_for_k(k)
    rec = np.clip(np.asarray(q, dtype=np.float64) * step, 0, 255)
    return rec.astype(np.uint8)


def encode_uniform(img, path, k):
    """Write the baseline file. Returns the number of bits on disk."""
    height, width = img.shape
    q = uniform_quantize(img, k)
    body = "".join(format(int(v), "0%db" % k) for v in q.ravel())
    header = format(height, "016b") + format(width, "016b") + format(k, "03b")
    return write_bits(header + body, path)


def decode_uniform(path):
    """Rebuild the image using only the file."""
    bits = read_bits(path)
    height = int(bits[0:16], 2)
    width = int(bits[16:32], 2)
    k = int(bits[32:35], 2)
    pos = 35
    vals = np.empty(height * width, dtype=np.int64)
    for i in range(height * width):
        vals[i] = int(bits[pos:pos + k], 2)
        pos += k
    return uniform_dequantize(vals.reshape(height, width), k)
