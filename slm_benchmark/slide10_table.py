import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(10.5, 4.6), dpi=300)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")
ax.axis("off")

# Colors matching Slides 2–9
C_DARK = "#1F2937"
C_MUTED = "#6B7280"
C_ROW_ALT = "#F9FAFB"
C_BORDER = "#E5E7EB"
C_FP16 = "#6B9E78"
C_INT8 = "#5B8E94"
C_NF4 = "#E76F51"
C_OOM_BG = "#FEE2E2"
C_OOM_TXT = "#DC2626"
C_WIN_NF4_BG = "#FFF7ED"
C_WIN_FP16_BG = "#F0FDF4"

headers = [
    ("Metric / Dimension", C_DARK),
    ("FP16 (Dense)", C_FP16),
    ("INT8 (LLM.int8)", C_INT8),
    ("INT4 (NF4)", C_NF4),
    ("Engineering Winner", C_DARK),
]

rows = [
    {
        "metric": ("Peak Allocated VRAM", "Model footprint at rest"),
        "fp16": ("~7.26 GB", "Baseline", "normal"),
        "int8": ("~3.90 GB", "-46% reduction", "normal"),
        "nf4": ("~2.41 GB", "-67% reduction", "win_nf4"),
        "winner": ("INT4 (NF4)", C_NF4),
    },
    {
        "metric": ("Single-Stream Decode", "Batch size = 1 latency"),
        "fp16": ("Moderate", "Native Tensor Cores", "normal"),
        "int8": ("Slowest", "Outlier routing penalty", "normal"),
        "nf4": ("Fastest", "On-the-fly dequant", "win_nf4"),
        "winner": ("INT4 (NF4)", C_NF4),
    },
    {
        "metric": ("Energy per Token", "Efficiency (J / token)"),
        "fp16": ("Low", "Short decode duration", "normal"),
        "int8": ("Highest", "Latency-driven draw", "normal"),
        "nf4": ("Competitive", "Low power + fast dequant", "win_nf4"),
        "winner": ("INT4 (NF4)", C_NF4),
    },
    {
        "metric": ("16K Context Headroom", "Remaining of 16.0 GB"),
        "fp16": ("OOM (>16 GB)", "Crashes at prefill", "oom"),
        "int8": ("3.82 GB free", "12.18 GB peak used", "normal"),
        "nf4": ("6.16 GB free", "9.84 GB peak used", "win_nf4"),
        "winner": ("INT4 (NF4)", C_NF4),
    },
    {
        "metric": ("Fluency & Reasoning", "WikiText-2 & ARC-C"),
        "fp16": ("Baseline", "Uncompressed reference", "normal"),
        "int8": ("Within ~1%", "Negligible drift", "normal"),
        "nf4": ("Within ~1–2%", "Quantile-preserved", "normal"),
        "winner": ("All Tiers (Tie)", "#4B5563"),
    },
]

col_x = [0.0, 0.24, 0.43, 0.62, 0.81]
col_w = [0.24, 0.19, 0.19, 0.19, 0.19]

n_rows = len(rows) + 1
row_h = 1.0 / n_rows

# Draw Header Row
header_y = 1.0 - row_h
ax.add_patch(FancyBboxPatch((0.005, header_y + 0.01), 0.99, row_h - 0.02,
                            boxstyle="round,pad=0.005,rounding_size=0.015",
                            facecolor="#F3F4F6", edgecolor="none"))

for idx, (title, accent) in enumerate(headers):
    cx = col_x[idx] + (0.02 if idx == 0 else col_w[idx] / 2)
    ha = "left" if idx == 0 else "center"
    ax.text(cx, header_y + row_h * 0.52, title,
            fontsize=11.5, fontweight="bold", color=accent, ha=ha, va="center")
    # Colored top accent bar on precision columns
    if idx in (1, 2, 3):
        ax.plot([col_x[idx] + 0.02, col_x[idx] + col_w[idx] - 0.02],
                [header_y + row_h - 0.015, header_y + row_h - 0.015],
                color=accent, linewidth=3.5, solid_capstyle="round")

# Draw Data Rows
for r_idx, r in enumerate(rows):
    y = 1.0 - (r_idx + 2) * row_h
    if r_idx % 2 == 1:
        ax.add_patch(plt.Rectangle((0.005, y), 0.99, row_h, facecolor=C_ROW_ALT, edgecolor="none", zorder=0))
    # Subtle horizontal divider
    ax.plot([0.01, 0.99], [y, y], color=C_BORDER, linewidth=0.9, zorder=1)

    # Col 0: Metric Name + Sub-caption
    ax.text(col_x[0] + 0.02, y + row_h * 0.63, r["metric"][0],
            fontsize=11, fontweight="bold", color=C_DARK, ha="left", va="center")
    ax.text(col_x[0] + 0.02, y + row_h * 0.30, r["metric"][1],
            fontsize=9, color=C_MUTED, ha="left", va="center")

    # Cols 1-3: Precision Cells
    for c_i, key in enumerate(["fp16", "int8", "nf4"], start=1):
        main_txt, sub_txt, style = r[key]
        cx = col_x[c_i] + col_w[c_i] / 2

        bg_color = None
        main_color = C_DARK
        if style == "oom":
            bg_color = C_OOM_BG
            main_color = C_OOM_TXT
        elif style == "win_nf4":
            bg_color = C_WIN_NF4_BG
            main_color = C_NF4
        elif style == "win_fp16":
            bg_color = C_WIN_FP16_BG
            main_color = C_FP16

        if bg_color:
            ax.add_patch(FancyBboxPatch((col_x[c_i] + 0.012, y + 0.012), col_w[c_i] - 0.024, row_h - 0.024,
                                        boxstyle="round,pad=0.003,rounding_size=0.012",
                                        facecolor=bg_color, edgecolor="none", zorder=1))

        ax.text(cx, y + row_h * 0.63, main_txt,
                fontsize=11, fontweight="bold", color=main_color, ha="center", va="center", zorder=2)
        ax.text(cx, y + row_h * 0.30, sub_txt,
                fontsize=8.8, color=C_MUTED if style != "oom" else C_OOM_TXT, ha="center", va="center", zorder=2)

    # Col 4: Winner Pill Badge
    win_txt, badge_color = r["winner"]
    bx = col_x[4] + col_w[4] / 2
    by = y + row_h * 0.5
    badge_w = 0.145
    badge_h = row_h * 0.46
    ax.add_patch(FancyBboxPatch((bx - badge_w / 2, by - badge_h / 2), badge_w, badge_h,
                                boxstyle="round,pad=0.004,rounding_size=0.02",
                                facecolor=badge_color, edgecolor="none", zorder=2))
    ax.text(bx, by, win_txt, fontsize=9.8, fontweight="bold", color="white", ha="center", va="center", zorder=3)

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
plt.tight_layout(pad=0.2)
plt.savefig("slide10_styled_table.png", dpi=300, bbox_inches="tight")
print("Saved slide10_styled_table.png")