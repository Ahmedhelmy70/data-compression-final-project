import csv
import json
import os
import sys
import tempfile

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from encoder import encode_image, SETTINGS           # noqa: E402
from decoder import decode_image                     # noqa: E402
from baseline import encode_uniform, decode_uniform  # noqa: E402
from load_data import load_dataset                   # noqa: E402

K_RANGE = list(range(1, 8))
TYPES = ["outdoor", "indoor", "text", "low_light"]


def one(items, encode, decode, setting, tmp):
    """Per-image results for one setting."""
    out = []
    for name, img, typ in items:
        bits = encode(img, tmp, setting)
        rec = decode(tmp)
        if rec.shape != img.shape:
            raise AssertionError("%s: shape %s != %s" % (name, rec.shape, img.shape))
        d = img.astype(np.float64) - rec.astype(np.float64)
        out.append({"name": name, "type": typ, "pixels": int(img.size),
                    "file_bits": int(bits), "sq_err": float(np.sum(d * d))})
    return out


def agg(rows):
    orig = sum(8 * r["pixels"] for r in rows)
    fb = sum(r["file_bits"] for r in rows)
    sq = sum(r["sq_err"] for r in rows)
    px = sum(r["pixels"] for r in rows)
    worst = min(rows, key=lambda r: 8 * r["pixels"] / r["file_bits"])
    return {"CR": orig / fb, "RMSE": (sq / px) ** 0.5,
            "worst": worst["name"], "worst_CR": 8 * worst["pixels"] / worst["file_bits"],
            "orig_bits": orig, "file_bits": fb}


def main():
    items = load_dataset(os.path.join(ROOT, "dataset_ready"), os.path.join(ROOT, "labels.csv"))
    tmp = os.path.join(tempfile.gettempdir(), "_dc_eval.bin")
    print("images: %d   pixels: %d" % (len(items), sum(i[1].size for i in items)))

    store = {}
    for tag, encode, decode, settings in (
            ("proposed", encode_image, decode_image, SETTINGS),
            ("baseline", encode_uniform, decode_uniform, K_RANGE)):
        store[tag] = {}
        for s in settings:
            store[tag][s] = one(items, encode, decode, s, tmp)
            a = agg(store[tag][s])
            print("  %-8s %-3s CR %6.3f  RMSE %7.3f" % (tag, s, a["CR"], a["RMSE"]))
    with open(os.path.join(ROOT, "raw_results.json"), "w") as f:
        json.dump(store, f)

    for tag, settings, label in (("proposed", SETTINGS, "setting"),
                                 ("baseline", K_RANGE, "k")):
        with open(os.path.join(ROOT, "results_%s.csv" % tag), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([label, "orig_bits", "file_bits", "CR", "RMSE", "worst_file", "worst_CR"])
            for s in settings:
                a = agg(store[tag][s])
                w.writerow([s, a["orig_bits"], a["file_bits"], round(a["CR"], 4),
                            round(a["RMSE"], 4), a["worst"], round(a["worst_CR"], 4)])
    print("wrote results_proposed.csv / results_baseline.csv")

    with open(os.path.join(ROOT, "results_by_type.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["type", "setting", "CR", "RMSE"])
        for t in TYPES:
            for s in SETTINGS:
                sub = [r for r in store["proposed"][s] if r["type"] == t]
                if sub:
                    a = agg(sub)
                    w.writerow([t, s, round(a["CR"], 4), round(a["RMSE"], 4)])
    print("wrote results_by_type.csv")

    P = [agg(store["proposed"][s]) for s in SETTINGS]
    B = [agg(store["baseline"][k]) for k in K_RANGE]

    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot([a["CR"] for a in P], [a["RMSE"] for a in P], "o-", lw=2,
            label="proposed (DPCM + Exp-Golomb)")
    ax.plot([a["CR"] for a in B], [a["RMSE"] for a in B], "s--", lw=2,
            label="baseline (uniform quantizer)")
    for s, a in zip(SETTINGS, P):
        ax.annotate("step %d" % s, (a["CR"], a["RMSE"]), textcoords="offset points",
                    xytext=(6, 5), fontsize=8)
    for k, a in zip(K_RANGE, B):
        ax.annotate("k=%d" % k, (a["CR"], a["RMSE"]), textcoords="offset points",
                    xytext=(6, -11), fontsize=8)
    ax.set_xlabel("compression ratio (CR)")
    ax.set_ylabel("RMSE")
    ax.set_title("Rate-distortion: proposed vs baseline (27 photos)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "rd_curve.png"), dpi=160)
    print("wrote rd_curve.png")

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, t in zip(axes.ravel(), TYPES):
        p = [agg([r for r in store["proposed"][s] if r["type"] == t]) for s in SETTINGS]
        b = [agg([r for r in store["baseline"][k] if r["type"] == t]) for k in K_RANGE]
        n = len([r for r in store["proposed"][SETTINGS[0]] if r["type"] == t])
        ax.plot([a["CR"] for a in p], [a["RMSE"] for a in p], "o-", label="proposed")
        ax.plot([a["CR"] for a in b], [a["RMSE"] for a in b], "s--", label="baseline")
        ax.set_title("%s (%d photos)" % (t, n))
        ax.set_xlabel("CR")
        ax.set_ylabel("RMSE")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Rate-distortion by image type")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "rd_by_type.png"), dpi=150)
    print("wrote rd_by_type.png")

    print("\n=== FINAL ===")
    for tag, settings, rows in (("proposed", SETTINGS, P), ("baseline", K_RANGE, B)):
        for s, a in zip(settings, rows):
            print("%-9s %-3s CR %6.3f RMSE %7.3f worst %s" %
                  (tag, s, a["CR"], a["RMSE"], a["worst"]))


if __name__ == "__main__":
    main()
