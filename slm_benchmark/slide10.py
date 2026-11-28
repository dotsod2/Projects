import glob
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 1. Load telemetry & evaluation files
df_bench = pd.read_csv("benchmark_results.csv")
df_kv = pd.read_csv("kv_sweep_results.csv")

# Aggregate mean throughput and static VRAM
summary = df_bench.groupby("Precision").agg(
    VRAM_GB=("Peak_VRAM_GB", "mean"),
    Throughput=("Throughput_tok_per_s", "mean"),
    Energy_J=("Energy_J_per_tok", "mean"),
).reset_index()

# Sort FP16 -> INT8 -> INT4
summary = summary.sort_values("VRAM_GB", ascending=False).reset_index(drop=True)

COLORS = ["#6B9E78", "#5B8E94", "#E76F51"]  # Sage (FP16), Slate Teal (INT8), Burnt Orange (NF4)
COLOR_TEXT = "#1F2937"

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#D1D5DB"

fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=300)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

# Calculate free VRAM headroom on a 16 GB card at 8K context (or static baseline)
vram_col = [c for c in df_kv.columns if "vram" in c.lower() or "mem" in c.lower()][0]
ctx_col = [c for c in df_kv.columns if "ctx" in c.lower() or "len" in c.lower() or "tok" in c.lower()][0]
prec_col = "Precision" if "Precision" in df_kv.columns else df_kv.columns[0]

kv_8k = df_kv[df_kv[ctx_col] == 8192].groupby(prec_col)[vram_col].mean()

for idx, row in summary.iterrows():
    prec_raw = row["Precision"]
    # Match precision key across CSVs
    key = "FP16" if "FP16" in prec_raw else ("INT8" if "8" in prec_raw else "INT4_NF4")
    used_8k = kv_8k.get(key, row["VRAM_GB"])
    headroom_8k = 16.0 - used_8k

    ax.scatter(
        headroom_8k, row["Throughput"],
        s=320, color=COLORS[idx], edgecolors="white", linewidth=2.0, zorder=5
    )
    ax.annotate(
        f"{key}\n({headroom_8k:.1f} GB free, {row['Throughput']:.1f} tok/s)",
        (headroom_8k, row["Throughput"]),
        textcoords="offset points", xytext=(0, 14),
        ha="center", fontsize=10, fontweight="bold", color=COLORS[idx]
    )

ax.set_title("Pareto Trade-Off: 8K VRAM Headroom vs. Decode Speed", fontsize=11.5, fontweight="bold", color=COLOR_TEXT, pad=12)
ax.set_xlabel("Free VRAM Headroom at 8K Context (GB, Higher is Better →)", fontsize=10.5, fontweight="bold", color=COLOR_TEXT)
ax.set_ylabel("Decode Throughput (tok/s, Higher is Better ↑)", fontsize=10.5, fontweight="bold", color=COLOR_TEXT)

ax.set_xlim(3.5, 11.5)
ax.set_ylim(0, summary["Throughput"].max() * 1.32)
ax.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
plt.savefig("slide10_pareto_synthesis.png", dpi=300, bbox_inches="tight")
print("Saved slide10_pareto_synthesis.png")