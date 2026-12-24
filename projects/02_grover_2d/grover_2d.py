from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# 4-qubit search space: N = 16 states (0000 to 1111)
n_qubits = 4
N = 2 ** n_qubits
target = 11  # Secret key: 1011 in binary
target_bits = f"{target:0{n_qubits}b}"

# Basis vectors for the 2D Grover subspace
s = np.ones(N) / np.sqrt(N)  # Uniform superposition |s>
w = np.zeros(N)
w[target] = 1.0              # Target state |w>

w_perp = np.ones(N)
w_perp[target] = 0.0
w_perp /= np.linalg.norm(w_perp)  # Uniform superposition of all non-target states |w_perp>


def oracle(state):
    """Flip the sign of the target amplitude (reflection across |w_perp>)."""
    out = state.copy()
    out[target] *= -1.0
    return out


def diffuser(state):
    """Reflect around the uniform superposition |s> (inversion about the mean)."""
    return 2.0 * np.dot(s, state) * s - state


def project_2d(state):
    """Return (x, y) coordinates in the (|w_perp>, |w>) plane."""
    return float(np.dot(w_perp, state)), float(np.dot(w, state))


# Optimal number of iterations: floor((pi / 4) * sqrt(N))
opt_steps = int(np.floor((np.pi / 4) * np.sqrt(N)))
max_steps = 8

# Run exact N-dimensional simulation and log each step
state = s.copy()
history_states = [state.copy()]
history_xy = [project_2d(state)]
oracle_after_step0_xy = project_2d(oracle(state))

for _ in range(max_steps):
    state = diffuser(oracle(state))
    history_states.append(state.copy())
    history_xy.append(project_2d(state))

# Print step-by-step table in terminal
print(f"Grover's Algorithm Simulation | N = {N} ({n_qubits} qubits) | Target = |{target_bits}>")
print(f"Optimal steps ~ (pi/4)*sqrt({N}) = {(np.pi / 4) * np.sqrt(N):.2f} -> {opt_steps} iterations\n")
print(f"{'Step':>4s} | {'Angle (deg)':>11s} | {'x (<w_perp|psi>)':>16s} | {'y (<w|psi>)':>11s} | {'P(target)':>10s}")
print("-" * 66)
for k, (x, y) in enumerate(history_xy):
    angle_deg = np.rad2deg(np.arctan2(y, x))
    prob = y ** 2
    tag = "  <-- PEAK" if k == opt_steps else ("  (over-rotation)" if k == opt_steps + 1 else "")
    print(f"{k:4d} | {angle_deg:11.2f} | {x:+16.4f} | {y:+11.4f} | {prob * 100:9.2f}%{tag}")

# Build 3-panel figure
fig, (ax_geo, ax_bars, ax_curve) = plt.subplots(
    1, 3, figsize=(16, 5.4), gridspec_kw={"width_ratios": [1.15, 1.3, 1.1]}
)
fig.suptitle(
    f"Grover's Algorithm: 2D Geometric Rotation & Probability Amplification (N = {N}, Target = |{target_bits}>)",
    fontsize=13.5,
    fontweight="bold",
)

# --- Panel 1: 2D Grover Subspace ---
circle_t = np.linspace(0, 2 * np.pi, 300)
ax_geo.plot(np.cos(circle_t), np.sin(circle_t), color="#cccccc", linewidth=1.2, zorder=1)
ax_geo.axhline(0, color="#777777", linewidth=0.9, zorder=1)
ax_geo.axvline(0, color="#777777", linewidth=0.9, zorder=1)

# Uniform state |s> reflection axis
sx, sy = history_xy[0]
ax_geo.plot(
    [-1.12 * sx, 1.12 * sx],
    [-1.12 * sy, 1.12 * sy],
    linestyle="--",
    color="#f2a65a",
    linewidth=1.6,
    label="Reflection axis |s>",
    zorder=2,
)

# Show the first Oracle flip from k=0 (reflecting across horizontal axis)
ox, oy = oracle_after_step0_xy
ax_geo.plot([sx, ox], [sy, oy], linestyle=":", color="#999999", linewidth=1.2, zorder=2)
ax_geo.annotate(
    "",
    xy=(ox, oy),
    xytext=(0, 0),
    arrowprops=dict(arrowstyle="-|>", lw=1.6, ls=":", color="#999999", mutation_scale=13),
)
ax_geo.text(ox + 0.04, oy - 0.08, "Oracle flip", fontsize=8.5, color="#666666")

# Plot vectors for steps 0..4
step_styles = [
    (0, "#7f8c8d", "-",  2.0, "k=0: Start |s> (6.3%)"),
    (1, "#5dade2", "-",  2.2, f"k=1 ({history_xy[1][1]**2 * 100:.1f}%)"),
    (2, "#2471a3", "-",  2.4, f"k=2 ({history_xy[2][1]**2 * 100:.1f}%)"),
    (3, "#27ae60", "-",  3.0, f"k=3: Peak ({history_xy[3][1]**2 * 100:.1f}%)"),
    (4, "#e74c3c", "--", 2.2, f"k=4: Over-rot. ({history_xy[4][1]**2 * 100:.1f}%)"),
]

for k, color, ls, lw, lbl in step_styles:
    xk, yk = history_xy[k]
    ax_geo.annotate(
        "",
        xy=(xk, yk),
        xytext=(0, 0),
        arrowprops=dict(arrowstyle="-|>", lw=lw, ls=ls, color=color, mutation_scale=15),
        zorder=4 if k == opt_steps else 3,
    )
    ax_geo.plot([], [], color=color, linestyle=ls, linewidth=lw, label=lbl)

ax_geo.text(1.07, 0.03, r"$|w_\perp\rangle$", fontsize=10, fontweight="bold", ha="left", va="bottom")
ax_geo.text(0.04, 1.08, f"$|w\\rangle = |{target_bits}\\rangle$", fontsize=10, fontweight="bold", ha="left", va="bottom", color="#27ae60")
ax_geo.set_xlim(-1.18, 1.36)
ax_geo.set_ylim(-0.68, 1.28)
ax_geo.set_aspect("equal")
ax_geo.axis("off")
ax_geo.set_title("2D Plane: Two Reflections = 2θ Rotation", fontsize=10.5, pad=6)
ax_geo.legend(loc="lower left", fontsize=8.2, frameon=True, framealpha=0.92)

# --- Panel 2: All 16 Bitstring Probabilities at Optimal Step ---
bit_labels = [f"{i:0{n_qubits}b}" for i in range(N)]
probs_opt = history_states[opt_steps] ** 2
bar_colors = ["#27ae60" if i == target else "#5d6d7e" for i in range(N)]

bars = ax_bars.bar(bit_labels, probs_opt, color=bar_colors, width=0.68)
ax_bars.axhline(1.0 / N, linestyle="--", color="#f2a65a", linewidth=1.4, label=f"Initial uniform ({100 / N:.2f}%)")
ax_bars.text(
    target,
    probs_opt[target] + 0.03,
    f"{probs_opt[target] * 100:.1f}%",
    ha="center",
    va="bottom",
    fontsize=9.5,
    fontweight="bold",
    color="#1e8449",
)
ax_bars.set_ylim(0, 1.14)
ax_bars.set_ylabel("Measurement Probability")
ax_bars.set_xlabel("4-Qubit Bitstring")
ax_bars.set_title(f"Output Distribution After k = {opt_steps} Iterations", fontsize=10.5, pad=6)
ax_bars.tick_params(axis="x", rotation=60, labelsize=8.5)
ax_bars.grid(axis="y", linestyle=":", alpha=0.5)
ax_bars.legend(loc="upper left", fontsize=8.5)

# --- Panel 3: Success Probability & Over-Rotation ---
theta = np.arcsin(1.0 / np.sqrt(N))
k_smooth = np.linspace(0, max_steps, 300)
p_smooth = np.sin((2 * k_smooth + 1) * theta) ** 2

k_vals = np.arange(max_steps + 1)
p_vals = np.array([xy[1] ** 2 for xy in history_xy])

ax_curve.plot(k_smooth, p_smooth, linestyle="--", color="#85c1e9", linewidth=1.6, label=r"$\sin^2((2k+1)\theta)$")
ax_curve.plot(k_vals, p_vals, "o-", color="#2471a3", linewidth=1.5, markersize=6, label="Discrete steps")
ax_curve.plot(opt_steps, p_vals[opt_steps], "o", color="#27ae60", markersize=9, zorder=5)
ax_curve.plot(opt_steps + 1, p_vals[opt_steps + 1], "o", color="#e74c3c", markersize=8, zorder=5)

ax_curve.annotate(
    f"Peak: k={opt_steps}\n({p_vals[opt_steps]*100:.1f}%)",
    xy=(opt_steps, p_vals[opt_steps]),
    xytext=(opt_steps + 0.7, 0.96),
    arrowprops=dict(arrowstyle="->", color="#27ae60", lw=1.2),
    fontsize=8.8,
    fontweight="bold",
    color="#1e8449",
)
ax_curve.annotate(
    "Over-rotation",
    xy=(opt_steps + 1, p_vals[opt_steps + 1]),
    xytext=(opt_steps + 1.5, 0.66),
    arrowprops=dict(arrowstyle="->", color="#e74c3c", lw=1.2),
    fontsize=8.5,
    color="#c0392b",
)

ax_curve.set_xlim(-0.3, max_steps + 0.3)
ax_curve.set_ylim(-0.04, 1.14)
ax_curve.set_xticks(k_vals)
ax_curve.set_xlabel("Grover Iterations (k)")
ax_curve.set_ylabel("Target Probability P(|w>)")
ax_curve.set_title("Success Probability vs. Iterations", fontsize=10.5, pad=6)
ax_curve.grid(True, linestyle=":", alpha=0.5)
ax_curve.legend(loc="lower right", fontsize=8.5)

fig.tight_layout(rect=[0, 0, 1, 0.92])

output_path = Path(__file__).resolve().parent / "grover_2d.png"
fig.savefig(output_path, dpi=150, bbox_inches="tight")
print(f"\nPlot saved: {output_path}")
plt.show()