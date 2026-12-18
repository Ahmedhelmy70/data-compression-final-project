"""Redraw the rate-distortion figures from raw_results.json (no re-encoding)."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
store = json.load(open(os.path.join(ROOT, "raw_results.json")))


def agg(rows):
    orig = sum(8 * r["pixels"] for r in rows)
    fb = sum(r["file_bits"] for r in rows)
    sq = sum(r["sq_err"] for r in rows)
    px = sum(r["pixels"] for r in rows)
    return {"CR": orig / fb, "RMSE": (sq / px) ** 0.5}


P = [agg(store["proposed"][s]) for s in sorted(store["proposed"], key=int)]
B = [agg(store["baseline"][k]) for k in sorted(store["baseline"], key=int)]
PS = sorted(store["proposed"], key=int)
BK = sorted(store["baseline"], key=int)

fig, ax = plt.subplots(figsize=(7.5, 5))
ax.plot([a["CR"] for a in P], [a["RMSE"] for a in P], "o-", lw=2,
        label="proposed (DPCM + Exp-Golomb)")
ax.plot([a["CR"] for a in B], [a["RMSE"] for a in B], "s--", lw=2,
        label="baseline (uniform quantizer)")
for s, a in zip(PS, P):
    ax.annotate("step %s" % s, (a["CR"], a["RMSE"]), textcoords="offset points",
                xytext=(7, 7), fontsize=8)
for i, (k, a) in enumerate(zip(BK, B)):
    dy = 9 if i % 2 else -14
    dx = -34 if i >= len(BK) - 2 else 7
    ax.annotate("k=%s" % k, (a["CR"], a["RMSE"]), textcoords="offset points",
                xytext=(dx, dy), fontsize=8)
ax.set_xlabel("compression ratio (CR)")
ax.set_ylabel("RMSE")
ax.set_title("Rate-distortion: proposed vs baseline (27 photos)")
ax.grid(True, alpha=0.3)
ax.legend(loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "rd_curve.png"), dpi=160)
print("redrew rd_curve.png")
