from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import FancyArrowPatch

# Base state and 2x2 gate matrices
ket_0 = np.array([1.0, 0.0])
H = (1 / np.sqrt(2)) * np.array([[1.0, 1.0],
                                 [1.0, -1.0]])
Z = np.array([[1.0, 0.0],
              [0.0, -1.0]])
X = np.array([[0.0, 1.0],
              [1.0, 0.0]])

# (Gate name, matrix, reflection axis angle, description)
sequence = [
    ("H", H, 22.5, "H: Reflection across 22.5° axis -> |+> (50% / 50%)"),
    ("Z", Z, 0.0,  "Z: Reflection across |0> axis -> |-> (y sign flipped)"),
    ("H", H, 22.5, "H: Negative sign interference -> |1> (100%)"),
    ("X", X, 45.0, "X (NOT): Reflection across 45° axis -> return to |0>"),
]


def shortest_angle_diff(a0, a1):
    return (a1 - a0 + np.pi) % (2 * np.pi) - np.pi


def ease_in_out(t):
    return 0.5 * (1.0 - np.cos(np.pi * t))


def clean_num(val):
    return 0.0 if abs(val) < 1e-6 else val


# Pre-generate animation frames (fps=20 -> 1 frame = 50 ms)
frames = []
state = ket_0.copy()
initial_hold = 18
move_frames = 24
hold_frames = 20

for _ in range(initial_hold):
    frames.append({
        "x": state[0], "y": state[1],
        "ghost": None,
        "arc_x": [], "arc_y": [],
        "mirror": None,
        "title": "Start: |0>",
        "subtitle": "H -> Z -> H = X  (Return to start with X)",
    })

for gate_name, gate, mirror_deg, desc in sequence:
    next_state = gate @ state
    a0 = np.arctan2(state[1], state[0])
    a1 = np.arctan2(next_state[1], next_state[0])
    diff = shortest_angle_diff(a0, a1)
    ghost = (state[0], state[1])

    # Transition frames
    for k in range(1, move_frames + 1):
        t = ease_in_out(k / move_frames)
        theta = a0 + diff * t
        arc_thetas = np.linspace(a0, theta, 40)
        frames.append({
            "x": np.cos(theta), "y": np.sin(theta),
            "ghost": ghost,
            "arc_x": np.cos(arc_thetas), "arc_y": np.sin(arc_thetas),
            "mirror": mirror_deg,
            "title": f"Applying gate: {gate_name}",
            "subtitle": desc,
        })

    # Short hold on arrival (to read the vector and percentages)
    full_arc = np.linspace(a0, a0 + diff, 40)
    for _ in range(hold_frames):
        frames.append({
            "x": next_state[0], "y": next_state[1],
            "ghost": ghost,
            "arc_x": np.cos(full_arc), "arc_y": np.sin(full_arc),
            "mirror": mirror_deg,
            "title": f"{gate_name} complete",
            "subtitle": desc,
        })

    state = next_state

# Plot layout
fig, (ax_c, ax_b) = plt.subplots(1, 2, figsize=(9.6, 4.9), gridspec_kw={"width_ratios": [1.15, 1.0]})
fig.subplots_adjust(left=0.05, right=0.95, bottom=0.13, top=0.80, wspace=0.22)

main_title = fig.text(0.5, 0.93, "", ha="center", va="center", fontsize=14, fontweight="bold")
sub_title = fig.text(0.5, 0.87, "", ha="center", va="center", fontsize=10, color="#444444")

# Left panel: Unit circle
circle_t = np.linspace(0, 2 * np.pi, 300)
ax_c.plot(np.cos(circle_t), np.sin(circle_t), color="#cccccc", linewidth=1.3, zorder=1)
ax_c.axhline(0, color="#888888", linewidth=0.8, zorder=1)
ax_c.axvline(0, color="#888888", linewidth=0.8, zorder=1)
ax_c.text(1.13, 0.0, "|0>", va="center", ha="left", fontsize=10, fontweight="bold", color="#e07a5f")
ax_c.text(0.0, 1.13, "|1>", va="bottom", ha="center", fontsize=10, fontweight="bold", color="#3d405b")
ax_c.text(-1.12, 0.0, "-|0>", va="center", ha="right", fontsize=8.5, color="#888888")
ax_c.text(0.0, -1.12, "-|1>", va="top", ha="center", fontsize=8.5, color="#888888")

mirror_line, = ax_c.plot([], [], linestyle="--", color="#f2a65a", linewidth=1.5, alpha=0.9, zorder=2, label="Mirror axis")
trail_line, = ax_c.plot([], [], color="#1f77b4", linewidth=2.2, alpha=0.45, zorder=2)
proj_v, = ax_c.plot([], [], linestyle=":", color="#999999", linewidth=1.0, zorder=2)
proj_h, = ax_c.plot([], [], linestyle=":", color="#999999", linewidth=1.0, zorder=2)
comp_x, = ax_c.plot([], [], color="#e07a5f", linewidth=3.0, alpha=0.75, zorder=3)
comp_y, = ax_c.plot([], [], color="#3d405b", linewidth=3.0, alpha=0.75, zorder=3)

ghost_arrow = FancyArrowPatch((0, 0), (1, 0), arrowstyle="-|>", mutation_scale=15, lw=2.0, color="#bbbbbb", zorder=3)
live_arrow = FancyArrowPatch((0, 0), (1, 0), arrowstyle="-|>", mutation_scale=18, lw=2.8, color="#1f77b4", zorder=4)
ax_c.add_patch(ghost_arrow)
ax_c.add_patch(live_arrow)

state_label = ax_c.text(0.0, -1.33, "", ha="center", va="center", fontsize=10, fontweight="bold", color="#222222")
ax_c.set_xlim(-1.42, 1.42)
ax_c.set_ylim(-1.44, 1.38)
ax_c.set_aspect("equal")
ax_c.axis("off")

# Right panel: Born rule bars
bars = ax_b.bar(["|0>", "|1>"], [1.0, 0.0], color=["#e07a5f", "#3d405b"], width=0.52)
ax_b.set_ylim(0, 1.24)
ax_b.set_ylabel("Probability (amplitude^2)")
ax_b.set_title("Born Rule: Instantaneous Measurement Probability", fontsize=10.5, pad=8)
ax_b.grid(axis="y", linestyle=":", alpha=0.5)

bar_centers = [b.get_x() + b.get_width() / 2 for b in bars]
pct_labels = [
    ax_b.text(bar_centers[0], 1.04, "", ha="center", va="bottom", fontsize=10, fontweight="bold"),
    ax_b.text(bar_centers[1], 0.04, "", ha="center", va="bottom", fontsize=10, fontweight="bold"),
]


def update(i):
    f = frames[i]
    x, y = f["x"], f["y"]
    p0, p1 = x ** 2, y ** 2

    live_arrow.set_positions((0, 0), (x, y))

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
            [-1.15 * np.cos(m_rad), 1.15 * np.cos(m_rad)],
            [-1.15 * np.sin(m_rad), 1.15 * np.sin(m_rad)],
        )
        mirror_line.set_visible(True)

    comp_x.set_data([0, x], [0, 0])
    comp_y.set_data([0, 0], [0, y])
    proj_v.set_data([x, x], [0, y])
    proj_h.set_data([0, x], [y, y])

    state_label.set_text(f"Vector: [{clean_num(x):+.2f}, {clean_num(y):+.2f}]")

    bars[0].set_height(p0)
    bars[1].set_height(p1)
    pct_labels[0].set_position((bar_centers[0], p0 + 0.04))
    pct_labels[0].set_text(f"{p0 * 100:.1f}%")
    pct_labels[1].set_position((bar_centers[1], p1 + 0.04))
    pct_labels[1].set_text(f"{p1 * 100:.1f}%")

    main_title.set_text(f["title"])
    sub_title.set_text(f["subtitle"])
    return (live_arrow, ghost_arrow, trail_line, mirror_line, comp_x, comp_y, proj_v, proj_h, state_label, *bars, *pct_labels)


ani = FuncAnimation(fig, update, frames=len(frames), interval=50, blit=False, repeat=True)

output_path = Path(__file__).resolve().parent / "qubit_animation.gif"
print("Saving GIF (this may take a few seconds)...")
ani.save(output_path, writer="pillow", fps=20)
print(f"Saved: {output_path}")
plt.show()