from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ket_0 = np.array([1.0, 0.0])
ket_1 = np.array([0.0, 1.0])

H = (1 / np.sqrt(2)) * np.array([[1.0, 1.0],
                                 [1.0, -1.0]])

X = np.array([[0.0, 1.0],
              [1.0, 0.0]])

Z = np.array([[1.0, 0.0],
              [0.0, -1.0]])

states = [
    ("Start: |0>", ket_0),
    ("H|0> = |+>", H @ ket_0),
    ("H|1> = |->", H @ ket_1),
    ("H(H|1>) = |1>", H @ (H @ ket_1)),
]

# 2-row figure: unit circle on top, probability histogram on bottom
fig, axes = plt.subplots(
    2,
    len(states),
    figsize=(14, 6.8),
    gridspec_kw={"height_ratios": [1.35, 1.0]},
)
fig.suptitle("Single-Qubit State Vectors and Born Rule (2D Real Slice)", fontsize=14, fontweight="bold")

circle_theta = np.linspace(0, 2 * np.pi, 300)

for i, (title, state) in enumerate(states):
    ax_c = axes[0, i]
    ax_b = axes[1, i]
    x, y = state
    probs = state ** 2

    # Unit circle and axes
    ax_c.plot(np.cos(circle_theta), np.sin(circle_theta), color="#bbbbbb", linewidth=1.2)
    ax_c.axhline(0, color="#666666", linewidth=0.8)
    ax_c.axvline(0, color="#666666", linewidth=0.8)
    ax_c.text(1.10, 0.0, "|0>", va="center", ha="left", fontsize=10, fontweight="bold")
    ax_c.text(0.0, 1.10, "|1>", va="bottom", ha="center", fontsize=10, fontweight="bold")

    # Amplitude projections onto the x and y axes
    ax_c.plot([x, x], [0, y], linestyle="--", color="#e07a5f", linewidth=1.0, alpha=0.85)
    ax_c.plot([0, x], [y, y], linestyle="--", color="#3d405b", linewidth=1.0, alpha=0.85)

    # State vector arrow
    ax_c.annotate(
        "",
        xy=(x, y),
        xytext=(0, 0),
        arrowprops=dict(arrowstyle="-|>", lw=2.5, color="#1f77b4", mutation_scale=16),
    )

    ax_c.set_xlim(-1.35, 1.45)
    ax_c.set_ylim(-1.35, 1.45)
    ax_c.set_aspect("equal")
    ax_c.axis("off")
    ax_c.set_title(f"{title}\n[{x:+.2f}, {y:+.2f}]", fontsize=11, pad=6)

    # Probability bars (Born rule: amplitude^2)
    bars = ax_b.bar(["|0>", "|1>"], probs, color=["#e07a5f", "#3d405b"], width=0.55)
    ax_b.set_ylim(0, 1.22)
    if i == 0:
        ax_b.set_ylabel("Probability (amplitude^2)")
    ax_b.grid(axis="y", linestyle=":", alpha=0.5)

    for bar, p in zip(bars, probs):
        ax_b.text(
            bar.get_x() + bar.get_width() / 2,
            p + 0.04,
            f"{p * 100:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

fig.tight_layout(rect=[0, 0, 1, 0.93])

# Save to the script's directory
output_path = Path(__file__).resolve().parent / "qubit_unit_circle.png"
fig.savefig(output_path, dpi=150, bbox_inches="tight")
print(f"\nPlot saved: {output_path}")
plt.show()