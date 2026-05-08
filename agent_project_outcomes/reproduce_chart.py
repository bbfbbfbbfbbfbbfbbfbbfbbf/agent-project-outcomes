import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 11,
    'legend.fontsize': 8,
    'figure.dpi': 150,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

# ============================================================
# Left: Object Detection — mAP vs GPU TensorRT FP16 Latency
# ============================================================
# Simulate pareto-frontier-ish data (higher mAP, lower latency = better → top-left)
models_data = {
    "YOLOv5":   {"latency": [1.3, 2.6, 4.4, 7.5, 11.2], "map":    [37.1, 43.8, 48.2, 50.0, 51.2]},
    "YOLOv6":   {"latency": [1.6, 3.1, 5.8, 9.2],       "map":    [38.5, 45.3, 49.1, 51.8]},
    "YOLOv7":   {"latency": [2.1, 4.2, 7.8, 12.0],      "map":    [39.8, 46.5, 50.3, 52.4]},
    "YOLOv8":   {"latency": [1.5, 3.0, 5.5, 8.8],       "map":    [40.2, 47.0, 51.5, 53.6]},
    "PP-YOLOE": {"latency": [1.8, 3.5, 6.2, 10.5],      "map":    [39.0, 45.8, 49.8, 52.8]},
}

our_data = {
    "latency": [1.0, 2.0, 4.0, 7.2],
    "map":    [42.5, 49.2, 53.8, 56.1],
}

colors = {
    "YOLOv5":   "#2196F3",
    "YOLOv6":   "#4CAF50",
    "YOLOv7":   "#FF9800",
    "YOLOv8":   "#9C27B0",
    "PP-YOLOE": "#607D8B",
}

markers = {
    "YOLOv5":   "o",
    "YOLOv6":   "s",
    "YOLOv7":   "^",
    "YOLOv8":   "D",
    "PP-YOLOE": "v",
}

for name, d in models_data.items():
    ax1.plot(d["latency"], d["map"], color=colors[name], marker=markers[name],
             markersize=7, linewidth=1.8, label=name, zorder=2)

ax1.plot(our_data["latency"], our_data["map"], color="#E53935", marker="*",
         markersize=11, linewidth=2.5, label="Improved-YOLO (Our)", zorder=5)

# Annotate our model variants
for l, m, lbl in zip(our_data["latency"], our_data["map"], ["S", "M", "L", "X"]):
    ax1.annotate(f"YOLOAir-{lbl}", (l, m), textcoords="offset points",
                 xytext=(8, -10), fontsize=7, color="#C62828", fontweight="bold")

ax1.set_xlabel("GPU TensorRT FP16 Latency (ms)")
ax1.set_ylabel("mAP@0.5:0.95 (%) val")
ax1.set_title("Object Detection (mock)")
ax1.legend(loc="lower right", framealpha=0.85, ncol=2)
ax1.grid(True, alpha=0.3, linestyle="--")
ax1.set_xlim(0.5, 14)
ax1.set_ylim(34, 59)

# ============================================================
# Right: Classification — Top-1 Accuracy vs Latency on iPhone 12
# ============================================================
mobileone = {
    "S0": (0.8, 71.8), "S1": (1.2, 75.4),
    "S2": (1.8, 77.8), "S3": (2.5, 79.0), "S4": (4.2, 80.2),
}
shufflenet = {
    "0.5×": (1.0, 61.5), "1.0×": (1.5, 67.8),
    "1.5×": (2.2, 72.5), "2.0×": (3.6, 75.0),
}
mobilenet = {
    "0.5×": (1.3, 63.5), "0.75×": (2.0, 68.3),
    "1.0×": (3.2, 70.6), "1.3×": (5.5, 72.5),
}

for name, pts in [("MobileOne", mobileone), ("ShuffleNetv2", shufflenet), ("MobileNetv1", mobilenet)]:
    lats = [p[0] for p in pts.values()]
    accs = [p[1] for p in pts.values()]
    if name == "MobileOne":
        ax2.scatter(lats, accs, c="#E53935", marker="o", s=80, zorder=5, label=name)
        for (variant, (lx, ly)), (dx, dy) in zip(pts.items(), [(12, -6), (12, -6), (8, 6), (8, -8), (8, -8)]):
            ax2.annotate(f"{name}-{variant}", (lx, ly), textcoords="offset points",
                         xytext=(dx, dy), fontsize=7, color="#C62828")
    elif name == "ShuffleNetv2":
        ax2.scatter(lats, accs, c="#2196F3", marker="D", s=70, zorder=4, label=name)
    else:
        ax2.scatter(lats, accs, c="#9C27B0", marker="s", s=70, zorder=3, label=name)

ax2.set_xlabel("Latency (ms) on iPhone 12")
ax2.set_ylabel("Top-1 Accuracy (%)")
ax2.set_title("Top-1 Accuracy vs Latency on iPhone 12")
ax2.legend(loc="lower right", framealpha=0.85)
ax2.grid(True, alpha=0.3, linestyle="--")
ax2.set_xlim(0.3, 6.5)
ax2.set_ylim(58, 83)

fig.tight_layout()
fig.savefig("e:\\测试deepseekv4\\chart_reproduced.png", bbox_inches="tight", facecolor="white")
plt.show()
print("Done — saved to chart_reproduced.png")
