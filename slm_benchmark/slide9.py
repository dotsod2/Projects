import glob
import json
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 1. Parse all eval_*.json files in the current directory
eval_files = sorted(glob.glob("eval_*.json"))
print("Found evaluation files:", eval_files)

records = []
for fpath in eval_files:
    with open(fpath, "r") as f:
        data = json.load(f)

    # Infer precision tier from filename or JSON metadata
    fname = os.path.basename(fpath).upper()
    if "FP16" in fname:
        prec = "FP16"
    elif "INT8" in fname or "8BIT" in fname:
        prec = "INT8"
    elif "INT4" in fname or "NF4" in fname or "4BIT" in fname:
        prec = "INT4_NF4"
    else:
        prec = os.path.splitext(os.path.basename(fpath))[0]

    # Handle lm-evaluation-harness structure (`results` dict) or flat key-value JSON
    res_dict = data.get("results", data)
    row = {"Precision": prec}

    for task, metrics in res_dict.items():
        if isinstance(metrics, dict):
            # Look for perplexity vs accuracy metrics
            for k, v in metrics.items():
                if not isinstance(v, (int, float)) or "stderr" in k:
                    continue
                if "ppl" in k.lower() or "perplexity" in k.lower() or "word_perplexity" in k.lower():
                    row["Perplexity"] = float(v)
                elif "acc_norm" in k.lower():
                    row[task] = float(v) * 100.0 if v <= 1.0 else float(v)
                elif "acc" in k.lower() and task not in row:
                    row[task] = float(v) * 100.0 if v <= 1.0 else float(v)
        elif isinstance(metrics, (int, float)):
            if "ppl" in task.lower() or "perplexity" in task.lower():
                row["Perplexity"] = float(metrics)
            else:
                row[task] = float(metrics) * 100.0 if metrics <= 1.0 else float(metrics)

    records.append(row)

df_eval = pd.DataFrame(records)
print("\nParsed Evaluation Summary:\n", df_eval)

# Enforce consistent FP16 -> INT8 -> INT4_NF4 order
desired_order = [p for p in ["FP16", "INT8", "INT4_NF4"] if p in df_eval["Precision"].values]
if not desired_order:
    desired_order = df_eval["Precision"].tolist()
df_eval = df_eval.set_index("Precision").reindex(desired_order).reset_index()

# 2. Match Slide 2–8 Color Palette
COLORS = ["#A3C9A8", "#8AB1B5", "#E76F51"]  # Sage Green (FP16), Slate Blue (INT8), Burnt Orange (NF4)
COLOR_TEXT = "#1F2937"

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#D1D5DB"

has_ppl = "Perplexity" in df_eval.columns and df_eval["Perplexity"].notna().any()
task_cols = [c for c in df_eval.columns if c not in ("Precision", "Perplexity")]

if has_ppl and task_cols:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 4.2), dpi=300, gridspec_kw={"width_ratios": [1, 1.55]})
else:
    fig, ax2 = plt.subplots(1, 1, figsize=(7.2, 4.2), dpi=300)
    ax1 = None

fig.patch.set_facecolor("white")

# --- Subplot 1: Perplexity (Lower is Better) ---
if ax1 is not None:
    ax1.set_facecolor("white")
    x1 = np.arange(len(df_eval))
    bars1 = ax1.bar(
        x1, df_eval["Perplexity"], width=0.52,
        color=COLORS[:len(df_eval)], edgecolor="white", linewidth=1.5
    )
    for i, val in enumerate(df_eval["Perplexity"]):
        ax1.text(
            x1[i], val + (df_eval["Perplexity"].max() * 0.025),
            f"{val:.2f}", ha="center", va="bottom",
            fontsize=10.5, fontweight="bold", color=COLOR_TEXT
        )
    ax1.set_title("WikiText-2 Perplexity\n(Lower is Better ↓)", fontsize=11, fontweight="bold", color=COLOR_TEXT, pad=10)
    ax1.set_ylabel("Perplexity", fontsize=10.5, fontweight="bold", color=COLOR_TEXT)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(df_eval["Precision"], fontsize=9.5, fontweight="bold", color=COLOR_TEXT)
    ax1.set_ylim(0, df_eval["Perplexity"].max() * 1.25)
    ax1.yaxis.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

# --- Subplot 2: Zero-Shot Reasoning Benchmarks (%) ---
if task_cols:
    ax2.set_facecolor("white")
    x2 = np.arange(len(task_cols))
    n_precs = len(df_eval)
    total_width = 0.72
    bar_w = total_width / n_precs

    for idx, row in df_eval.iterrows():
        offsets = x2 - (total_width / 2) + (idx + 0.5) * bar_w
        vals = [row[t] for t in task_cols]
        ax2.bar(
            offsets, vals, width=bar_w * 0.92,
            color=COLORS[idx % len(COLORS)], edgecolor="white", linewidth=1.0,
            label=row["Precision"]
        )
        for j, v in enumerate(vals):
            if pd.notna(v):
                ax2.text(
                    offsets[j], v + 1.2,
                    f"{v:.1f}", ha="center", va="bottom",
                    fontsize=8.5, fontweight="bold", color=COLOR_TEXT, rotation=90 if len(task_cols) > 3 else 0
                )

    clean_tasks = [t.replace("_", "\n").upper() if len(t) > 10 else t.upper() for t in task_cols]
    ax2.set_title("Zero-Shot Reasoning Accuracy\n(Higher is Better ↑)", fontsize=11, fontweight="bold", color=COLOR_TEXT, pad=10)
    ax2.set_ylabel("Accuracy (%)", fontsize=10.5, fontweight="bold", color=COLOR_TEXT)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(clean_tasks, fontsize=9.5, fontweight="bold", color=COLOR_TEXT)
    ax2.set_ylim(0, 105)
    ax2.yaxis.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, facecolor="#F3F4F6", edgecolor="none", fontsize=9.5)

plt.tight_layout(w_pad=2.0)
plt.savefig("slide9_utility_eval.png", dpi=300, bbox_inches="tight")
print("Saved slide9_utility_eval.png")