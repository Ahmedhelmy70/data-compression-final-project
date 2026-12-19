def write_bits(bits, path):
    padding = (-len(bits)) % 8
    padded_bits = bits + ("0" * padding)

    data = bytearray()

    for i in range(0, len(padded_bits), 8):
        byte_bits = padded_bits[i:i + 8]
        data.append(int(byte_bits, 2))

    with open(path, "wb") as f:
        f.write(data)

    return len(data) * 8




def read_bits(path):
    with open(path, "rb") as f:
        data = f.read()

    bits = ""

    for byte in data:
        bits += f"{byte:08b}"

    return bits


