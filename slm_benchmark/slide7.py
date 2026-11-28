import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 1. Load benchmark telemetry
df = pd.read_csv("benchmark_results.csv")

# Maintain consistent FP16 -> INT8 -> INT4 ordering from Slides 5 & 6
order = (
    df.groupby("Precision")["Peak_VRAM_GB"]
    .mean()
    .sort_values(ascending=False)
    .index.tolist()
)

pwr_stats = df.groupby("Precision")["Avg_Power_W"].agg(["mean", "std"]).reindex(order)
eng_stats = df.groupby("Precision")["Energy_J_per_tok"].agg(["mean", "std"]).reindex(order)

print("Average Board Power (W):\n", pwr_stats)
print("\nEnergy per Token (J/tok):\n", eng_stats)

short_labels = [
    lbl.replace(" (Dense)", "\n(Dense)")
       .replace(" (BitsAndBytes)", "\n(INT8)")
       .replace(" (NF4 4-Bit)", "\n(NF4)")
    for lbl in order
]

# 2. Match Slide 2–6 Color Palette
BAR_COLORS = ["#A3C9A8", "#8AB1B5", "#E76F51"]  # Sage Green (FP16), Slate Blue (INT8), Burnt Orange (INT4)
COLOR_TEXT = "#1F2937"

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#D1D5DB"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 4.1), dpi=300)
fig.patch.set_facecolor("white")

x = np.arange(len(order))
bar_width = 0.55

# --- Subplot 1: Average Board Power (W) ---
ax1.set_facecolor("white")
ax1.bar(
    x, pwr_stats["mean"], width=bar_width, color=BAR_COLORS,
    edgecolor="white", linewidth=1.5,
    yerr=pwr_stats["std"].fillna(0), capsize=4, error_kw={"ecolor": COLOR_TEXT, "lw": 1.1}
)
for i, val in enumerate(pwr_stats["mean"]):
    err = pwr_stats["std"].fillna(0).iloc[i]
    ax1.text(
        x[i], val + err + (pwr_stats["mean"].max() * 0.03),
        f"{val:.1f} W", ha="center", va="bottom",
        fontsize=10.5, fontweight="bold", color=COLOR_TEXT
    )

ax1.set_title("Mean Board Power (Watts)", fontsize=11.5, fontweight="bold", color=COLOR_TEXT, pad=12)
ax1.set_ylabel("Board Power (W)", fontsize=11, fontweight="bold", color=COLOR_TEXT)
ax1.set_xticks(x)
ax1.set_xticklabels(short_labels, fontsize=10, fontweight="bold", color=COLOR_TEXT)
ax1.set_ylim(0, pwr_stats["mean"].max() * 1.25)
ax1.yaxis.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
ax1.set_axisbelow(True)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

# --- Subplot 2: Energy per Token (J/tok) ---
ax2.set_facecolor("white")
ax2.bar(
    x, eng_stats["mean"], width=bar_width, color=BAR_COLORS,
    edgecolor="white", linewidth=1.5,
    yerr=eng_stats["std"].fillna(0), capsize=4, error_kw={"ecolor": COLOR_TEXT, "lw": 1.1}
)
for i, val in enumerate(eng_stats["mean"]):
    err = eng_stats["std"].fillna(0).iloc[i]
    ax2.text(
        x[i], val + err + (eng_stats["mean"].max() * 0.03),
        f"{val:.2f} J", ha="center", va="bottom",
        fontsize=10.5, fontweight="bold", color=COLOR_TEXT
    )

ax2.set_title("Energy per Token (Lower is Better ↓)", fontsize=11.5, fontweight="bold", color=COLOR_TEXT, pad=12)
ax2.set_ylabel("Energy (Joules / token)", fontsize=11, fontweight="bold", color=COLOR_TEXT)
ax2.set_xticks(x)
ax2.set_xticklabels(short_labels, fontsize=10, fontweight="bold", color=COLOR_TEXT)
ax2.set_ylim(0, eng_stats["mean"].max() * 1.25)
ax2.yaxis.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
ax2.set_axisbelow(True)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

plt.tight_layout(w_pad=2.2)
plt.savefig("slide7_power_energy.png", dpi=300, bbox_inches="tight")
print("Saved slide7_power_energy.png")