import numpy as np
from file_handling import read_bits


def to_signed(u):
    """Undo the sign mapping: 0, 1, 2, 3, 4 ...  ->  0, -1, 1, -2, 2 ..."""
    u = np.asarray(u, dtype=np.int64)
    return np.where(u % 2 == 0, u // 2, -(u + 1) // 2)


def exp_golomb_decode(bits, pos, k):
    """Read one order-k code that starts at bits[pos]. Return (n, next_pos)."""
    first_one = bits.find("1", pos)            # the zeros before it give the length
    if first_one == -1:
        raise ValueError("file is cut off: no 1 found")
    zeros = first_one - pos
    end = first_one + zeros + k + 1            # the code is zeros + k + 1 digits long
    if end > len(bits):
        raise ValueError("file is cut off: code is incomplete")
    value = int(bits[first_one:end], 2)
    return value - (1 << k), end               # the encoder wrote n + 2^k


def dpcm_decode(q, step):
    """Rebuild the image from the indices q, using the encoder's predictions."""
    q = np.asarray(q, dtype=np.int64)
    height, width = q.shape
    qlist = q.tolist()                         # python ints can't wrap around like uint8
    recon = [[0] * width for _ in range(height)]
    for r in range(height):
        for c in range(width):
            if c > 0:
                pred = recon[r][c - 1]         # neighbour on the left
            elif r > 0:
                pred = recon[r - 1][c]         # no left neighbour, use the one above
            else:
                pred = 128                     # top-left corner has no neighbours
            recon[r][c] = min(255, max(0, pred + qlist[r][c] * step))
    return np.array(recon, dtype=np.uint8)


def decode_image(path):
    bits = read_bits(path)
    assert len(bits) >= 42, "file too short for the header"

    height = int(bits[0:16], 2)
    width = int(bits[16:32], 2)
    step = int(bits[32:40], 2)
    k = int(bits[40:42], 2)
    assert step >= 1, "bad header: step must be at least 1"

    # decode height * width codes and stop, so the end padding is never read
    pos = 42
    values = []
    for _ in range(height * width):
        n, pos = exp_golomb_decode(bits, pos, k)
        values.append(n)

    q = to_signed(values).reshape(height, width)
    return dpcm_decode(q, step)
