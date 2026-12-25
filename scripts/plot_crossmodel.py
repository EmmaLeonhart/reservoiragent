"""Draw docs/crossmodel_recall.png from the values in the FINDINGS.md results table.

Bars show the best run per model. Qwen2.5-1.5B has two seeds at its best
configuration, so the other seed is marked too.   Run:  python scripts/plot_crossmodel.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CHANCE = 1 / 6
ROWS = [  # label, reservoir nodes, best recall, other seed (or None)
    ("GPT-2-small", 512, 1.0, None),
    ("GPT-2-medium", 2048, CHANCE, None),
    ("Qwen2.5-0.5B", 2048, 1.0, None),
    ("Qwen2.5-1.5B", 2048, 1.0, 5 / 6),
    ("Hermes-3B, 4-bit", 2048, CHANCE, None),
]

fig, ax = plt.subplots(figsize=(8.5, 4.8))
w = 0.38
for x, (_, _, best, other) in enumerate(ROWS):
    ax.bar(x - w / 2, best, w, color="#1f6f8b", label="carried state (best run)" if x == 0 else None)
    ax.bar(x + w / 2, CHANCE, w, color="#c0392b", label="control (state wiped)" if x == 0 else None)
    if other is not None:
        ax.plot(x - w / 2, other, "o", ms=9, mfc="white", mec="#2b2b2b", mew=1.5, ls="none", label="other seed (0.83)")
ax.axhline(CHANCE, color="#777", ls="--", lw=1, label="chance (1/6)")
ax.set_xticks(range(len(ROWS)), [f"{m}\n{n} nodes" for m, n, _, _ in ROWS], fontsize=9)
ax.set_ylabel("cross-pass recall")
ax.set_ylim(0, 1.05)
ax.set_title("Cross-pass recall by model, best configuration tried", fontsize=11, pad=34)
ax.legend(fontsize=9, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(os.path.dirname(__file__), "..", "docs", "crossmodel_recall.png"), dpi=160)
