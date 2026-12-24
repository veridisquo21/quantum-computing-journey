from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.animation import FuncAnimation
from matplotlib.patches import FancyArrowPatch

# 4-qubit search space: N = 16 states (0000 to 1111)
n_qubits = 4
N = 2 ** n_qubits
target = 11  # Secret key: 1011
target_bits = f"{target:0{n_qubits}b}"
bit_labels = [f"{i:0{n_qubits}b}" for i in range(N)]

# Basis vectors spanning the 2D Grover plane
s = np.ones(N) / np.sqrt(N)
w = np.zeros(N)
w[target] = 1.0

w_perp = np.ones(N)
w_perp[target] = 0.0
w_perp /= np.linalg.norm(w_perp)

theta_s = np.arcsin(1.0 / np.sqrt(N))  # Angle of |s> from |w_perp>


def oracle(state):
    out = state.copy()
    out[target] *= -1.0
    return out


def diffuser(state):
    return 2.0 * np.dot(s, state) * s - state


def project_2d(state):
    return float(np.dot(w_perp, state)), float(np.dot(w, state))


def shortest_angle_diff(a0, a1):
    return (a1 - a0 + np.pi) % (2 * np.pi) - np.pi


def ease_in_out(t):
    return 0.5 * (1.0 - np.cos(np.pi * t))


# Pre-generate frames for 4 iterations (k=1..3 peak, k=4 over-rotation)
frames = []
state = s.copy()
initial_hold = 14
move_frames = 12
hold_frames = 10

x0, y0 = project_2d(state)
for _ in range(initial_hold):
    frames.append({
        "x": x0, "y": y0,
        "ghost": None,
        "arc_x": [], "arc_y": [],
        "mirror": None,
        "mirror_color": "#f2a65a",
        "is_over": False,
        "title": f"Start (k = 0): Uniform Superposition |s>  (N = {N})",
        "subtitle": f"All 16 bitstrings start equal at amplitude +0.25 (6.3% each) | Target = |{target_bits}>",
    })

for k in range(1, 5):
    steps = [
        (
            "Oracle",
            oracle,
            0.0,
            "#e74c3c",
            f"Iteration {k} — Step 1: Oracle (Phase Flip)",
            f"Reflect across |w_perp>: flip the sign of |{target_bits}> amplitude (probabilities unchanged)",
        ),
        (
            "Diffuser",
            diffuser,
            np.rad2deg(theta_s),
            "#f2a65a",
            f"Iteration {k} — Step 2: Diffuser (Inversion About Mean)" + ("  [PEAK]" if k == 3 else ("  [OVER-ROTATION]" if k == 4 else "")),
            "Reflect across |s>: net 2θ rotation toward |w>" if k < 4 else "Passed |w> (90°): extra iteration rotates away and lowers probability",
        ),
    ]

    for op_name, op_fn, mirror_deg, m_color, title, subtitle in steps:
        next_state = op_fn(state)
        sx, sy = project_2d(state)
        ex, ey = project_2d(next_state)
        a0 = np.arctan2(sy, sx)
        a1 = np.arctan2(ey, ex)
        diff = shortest_angle_diff(a0, a1)
        ghost = (sx, sy)
        is_over = (k == 4 and op_name == "Diffuser")

        # Smooth transition along unit circle (keeps norm = 1 at every frame)
        for m in range(1, move_frames + 1):
            t = ease_in_out(m / move_frames)
            theta = a0 + diff * t
            arc_t = np.linspace(a0, theta, 35)
            frames.append({
                "x": np.cos(theta), "y": np.sin(theta),
                "ghost": ghost,
                "arc_x": np.cos(arc_t), "arc_y": np.sin(arc_t),
                "mirror": mirror_deg,
                "mirror_color": m_color,
                "is_over": is_over,
                "title": title,
                "subtitle": subtitle,
            })

        # Hold after arrival
        extra = 22 if (k == 3 and op_name == "Diffuser") else (20 if is_over else hold_frames)
        full_arc = np.linspace(a0, a0 + diff, 35)
        for _ in range(extra):
            frames.append({
                "x": ex, "y": ey,
                "ghost": ghost,
                "arc_x": np.cos(full_arc), "arc_y": np.sin(full_arc),
                "mirror": mirror_deg,
                "mirror_color": m_color,
                "is_over": is_over,
                "title": title,
                "subtitle": subtitle,
            })

        state = next_state

# Figure layout: Left = 2D geometry, Right-Top = Amplitudes, Right-Bottom = Probabilities
fig = plt.figure(figsize=(11.6, 5.6))
gs = gridspec.GridSpec(2, 2, width_ratios=[1.05, 1.35], height_ratios=[1.05, 1.0], wspace=0.24, hspace=0.32)
fig.subplots_adjust(left=0.04, right=0.97, bottom=0.14, top=0.81)

ax_geo = fig.add_subplot(gs[:, 0])
ax_amp = fig.add_subplot(gs[0, 1])
ax_prob = fig.add_subplot(gs[1, 1])

main_title = fig.text(0.5, 0.94, "", ha="center", va="center", fontsize=13.5, fontweight="bold")
sub_title = fig.text(0.5, 0.88, "", ha="center", va="center", fontsize=9.8, color="#444444")

# --- Left Panel: 2D Grover Subspace ---
circle_t = np.linspace(0, 2 * np.pi, 300)
ax_geo.plot(np.cos(circle_t), np.sin(circle_t), color="#cccccc", linewidth=1.2, zorder=1)
ax_geo.axhline(0, color="#888888", linewidth=0.8, zorder=1)
ax_geo.axvline(0, color="#888888", linewidth=0.8, zorder=1)

# Static faint |s> reference line
ax_geo.plot(
    [-1.12 * np.cos(theta_s), 1.12 * np.cos(theta_s)],
    [-1.12 * np.sin(theta_s), 1.12 * np.sin(theta_s)],
    linestyle=":",
    color="#dddddd",
    linewidth=1.2,
    zorder=1,
)
ax_geo.text(1.13 * np.cos(theta_s), 1.13 * np.sin(theta_s) + 0.04, "|s>", fontsize=9, color="#b9770e", fontweight="bold")
ax_geo.text(1.08, -0.09, r"$|w_\perp\rangle$", fontsize=10, fontweight="bold", ha="left", va="top")
ax_geo.text(0.0, 1.11, f"$|w\\rangle = |{target_bits}\\rangle$", fontsize=10, fontweight="bold", ha="center", va="bottom", color="#1e8449")

mirror_line, = ax_geo.plot([], [], linestyle="--", color="#f2a65a", linewidth=1.8, alpha=0.95, zorder=2)
trail_line, = ax_geo.plot([], [], color="#2471a3", linewidth=2.2, alpha=0.45, zorder=2)

ghost_arrow = FancyArrowPatch((0, 0), (x0, y0), arrowstyle="-|>", mutation_scale=14, lw=1.8, color="#bbbbbb", zorder=3)
live_arrow = FancyArrowPatch((0, 0), (x0, y0), arrowstyle="-|>", mutation_scale=17, lw=2.8, color="#2471a3", zorder=4)
ax_geo.add_patch(ghost_arrow)
ax_geo.add_patch(live_arrow)

coord_text = ax_geo.text(0.0, -1.29, "", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#222222")
ax_geo.set_xlim(-1.32, 1.36)
ax_geo.set_ylim(-1.38, 1.32)
ax_geo.set_aspect("equal")
ax_geo.axis("off")

# --- Right-Top Panel: Amplitudes (shows negative flip + mean line) ---
amp_bars = ax_amp.bar(bit_labels, s, color=["#27ae60" if i == target else "#5d6d7e" for i in range(N)], width=0.68)
ax_amp.axhline(0, color="#555555", linewidth=0.9)
mean_line = ax_amp.axhline(float(np.mean(s)), linestyle="--", color="#f2a65a", linewidth=1.4, label="Mean amplitude")
ax_amp.set_ylim(-1.08, 1.08)
ax_amp.set_ylabel("Amplitude")
ax_amp.set_title("State Vector Amplitudes (Notice Sign Flip & Mean Inversion)", fontsize=10, pad=5)
ax_amp.set_xticklabels([])
ax_amp.grid(axis="y", linestyle=":", alpha=0.45)
ax_amp.legend(loc="upper left", fontsize=8.2, frameon=True)

# --- Right-Bottom Panel: Probabilities (amplitude^2) ---
prob_bars = ax_prob.bar(bit_labels, s ** 2, color=["#27ae60" if i == target else "#5d6d7e" for i in range(N)], width=0.68)
ax_prob.set_ylim(0, 1.18)
ax_prob.set_ylabel("Probability")
ax_prob.set_xlabel("4-Qubit Bitstring")
ax_prob.set_title("Measurement Probabilities (Born Rule: amplitude^2)", fontsize=10, pad=5)
ax_prob.tick_params(axis="x", rotation=55, labelsize=8.2)
ax_prob.grid(axis="y", linestyle=":", alpha=0.45)

target_pct = ax_prob.text(target, 0.10, "", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#1e8449")


def update(i):
    f = frames[i]
    x, y = f["x"], f["y"]

    # Reconstruct exact 16D state in the 2D Grover subspace
    psi = x * w_perp + y * w
    probs = psi ** 2
    mean_amp = float(np.mean(psi))

    # Update 2D geometry
    live_arrow.set_positions((0, 0), (x, y))
    live_arrow.set_color("#e74c3c" if f["is_over"] else ("#27ae60" if y ** 2 > 0.94 else "#2471a3"))

    if f["ghost"] is None:
        ghost_arrow.set_visible(False)
    else:
        ghost_arrow.set_positions((0, 0), f["ghost"])
        ghost_arrow.set_visible(True)

    trail_line.set_data(f["arc_x"], f["arc_y"])

    if f["mirror"] is None:
        mirror_line.set_visible(False)
    else:
        m_rad = np.deg2rad(f["mirror"])
        mirror_line.set_data(
            [-1.16 * np.cos(m_rad), 1.16 * np.cos(m_rad)],
            [-1.16 * np.sin(m_rad), 1.16 * np.sin(m_rad)],
        )
        mirror_line.set_color(f["mirror_color"])
        mirror_line.set_visible(True)

    angle_deg = np.rad2deg(np.arctan2(y, x))
    coord_text.set_text(f"Angle: {angle_deg:+.1f}°   |   P(|{target_bits}>) = {probs[target] * 100:.1f}%")

    # Update amplitude bars
    for idx, b in enumerate(amp_bars):
        b.set_height(psi[idx])
    amp_bars[target].set_color("#e74c3c" if psi[target] < 0 else "#27ae60")
    mean_line.set_ydata([mean_amp, mean_amp])

    # Update probability bars
    for idx, b in enumerate(prob_bars):
        b.set_height(probs[idx])
    prob_bars[target].set_color("#e74c3c" if f["is_over"] else "#27ae60")
    target_pct.set_position((target, probs[target] + 0.04))
    target_pct.set_text(f"{probs[target] * 100:.1f}%")
    target_pct.set_color("#c0392b" if f["is_over"] else "#1e8449")

    main_title.set_text(f["title"])
    sub_title.set_text(f["subtitle"])
    return (live_arrow, ghost_arrow, trail_line, mirror_line, coord_text, mean_line, target_pct, *amp_bars, *prob_bars)


ani = FuncAnimation(fig, update, frames=len(frames), interval=62, blit=False, repeat=True)

output_path = Path(__file__).resolve().parent / "grover_animation.gif"
print("Saving GIF (this may take a few seconds)...")
ani.save(output_path, writer="pillow", fps=16)
print(f"Saved: {output_path}")
plt.show()