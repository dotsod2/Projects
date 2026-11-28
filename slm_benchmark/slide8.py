import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 1. Load KV-cache sweep telemetry
df = pd.read_csv("kv_sweep_results.csv")

ctx_col = [c for c in df.columns if "ctx" in c.lower() or "len" in c.lower() or "tok" in c.lower()][0]
vram_col = [c for c in df.columns if "vram" in c.lower() or "mem" in c.lower()][0]
prec_col = "Precision" if "Precision" in df.columns else df.columns[0]

df_clean = df.copy()
df_clean[vram_col] = pd.to_numeric(df_clean[vram_col], errors="coerce")
df_clean = df_clean.dropna(subset=[vram_col])

order = (
    df_clean.groupby(prec_col)[vram_col]
    .min()
    .sort_values(ascending=False)
    .index.tolist()
)

# 2. Match Slide 2–7 Color Palette
LINE_COLORS = ["#6B9E78", "#5B8E94", "#E76F51"]  # Sage (FP16), Slate Teal (INT8), Burnt Orange (INT4)
MARKERS = ["o", "s", "^"]
COLOR_TEXT = "#1F2937"
COLOR_LIMIT = "#DC2626"

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#D1D5DB"

fig, ax = plt.subplots(figsize=(7.0, 4.3), dpi=300)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

# Shaded OOM danger zone above 16 GB
ax.axhspan(16.0, 18.8, color="#FEE2E2", alpha=0.55)
ax.axhline(16.0, color=COLOR_LIMIT, linestyle="--", linewidth=2.0, zorder=4)

# Place limit label cleanly on the right side so it doesn't collide with the top-left legend
ax.text(
    df_clean[ctx_col].max(), 16.25,
    "RTX 5060 Ti Physical Limit (16.0 GB VRAM)",
    fontsize=10, fontweight="bold", color=COLOR_LIMIT, ha="right", va="bottom"
)

max_ctx = df_clean[ctx_col].max()

# Plot each precision curve
for idx, prec in enumerate(order):
    sub = df_clean[df_clean[prec_col] == prec].groupby(ctx_col)[vram_col].mean().reset_index()
    sub = sub.sort_values(by=ctx_col)

    color = LINE_COLORS[idx % len(LINE_COLORS)]
    ax.plot(
        sub[ctx_col], sub[vram_col],
        color=color,
        marker=MARKERS[idx % len(MARKERS)],
        markersize=7.5, linewidth=2.6,
        label=prec, zorder=5
    )

    last_x = sub[ctx_col].iloc[-1]
    last_y = sub[vram_col].iloc[-1]
    ax.text(
        last_x, last_y + 0.45,
        f"{last_y:.2f} GB",
        fontsize=10, fontweight="bold",
        color=color,
        ha="center", va="bottom"
    )

    # Dashed OOM projection with label placed cleanly BELOW the red X marker
    if last_x < max_ctx and len(sub) >= 2:
        slope = (sub[vram_col].iloc[-1] - sub[vram_col].iloc[-2]) / (sub[ctx_col].iloc[-1] - sub[ctx_col].iloc[-2])
        proj_y = max(16.3, last_y + slope * (max_ctx - last_x))
        ax.plot(
            [last_x, max_ctx], [last_y, proj_y],
            color=color, linestyle=":", linewidth=2.2, alpha=0.85, zorder=4
        )
        ax.scatter(
            [max_ctx], [proj_y],
            color=COLOR_LIMIT, marker="X", s=115, zorder=6
        )
        ax.text(
            max_ctx, proj_y - 0.55,
            "OOM (>16 GB)",
            fontsize=9.5, fontweight="bold", color=COLOR_LIMIT,
            ha="center", va="top",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.85)
        )

# Format X-axis cleanly with token ticks
unique_ctx = sorted(df[ctx_col].unique())
ax.set_xticks(unique_ctx)
ax.set_xticklabels(
    [f"{int(c/1024)}K" if c >= 1024 else str(int(c)) for c in unique_ctx],
    fontsize=10.5, fontweight="bold", color=COLOR_TEXT
)

ax.set_xlabel("Prompt Context Length (Tokens)", fontsize=11.5, fontweight="bold", color=COLOR_TEXT)
ax.set_ylabel("Peak Allocated VRAM (GB)", fontsize=11.5, fontweight="bold", color=COLOR_TEXT)
ax.set_ylim(0, 18.8)
ax.set_xlim(0, max_ctx * 1.07)

ax.yaxis.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.tick_params(axis="y", labelsize=10.5, colors=COLOR_TEXT)

ax.legend(
    loc="upper left", frameon=True, facecolor="#F3F4F6",
    edgecolor="none", fontsize=10
)

plt.tight_layout()
plt.savefig("slide8_kv_scaling.png", dpi=300, bbox_inches="tight")
print("Saved slide8_kv_scaling.png")