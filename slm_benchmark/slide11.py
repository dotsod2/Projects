import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(10.5, 4.9), dpi=300)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")
ax.axis("off")

C_DARK = "#1F2937"
C_BODY = "#374151"
C_CARD_BG = "#F8FAFC"
C_BORDER = "#E2E8F0"

cards = [
    {
        "x": 0.01, "y": 0.52, "num": "01", "accent": "#6B9E78",
        "title": "Single-Stream Inference (bs = 1)",
        "p1": "All latency and throughput measurements isolate single-user local execution, where matrix-vector operations are heavily memory-bandwidth bound.",
        "p2": "Larger batch sizes amortize weight-read and dequantization costs across sequences, shifting the throughput crossover point between FP16 and quantized tiers."
    },
    {
        "x": 0.51, "y": 0.52, "num": "02", "accent": "#E76F51",
        "title": "Runtime & Kernel Backend",
        "p1": "bitsandbytes quantizes on the fly without calibration and performs runtime dequantization directly in the critical decode path.",
        "p2": "Fused W4A16 kernels (AWQ/GPTQ via Marlin in vLLM) or native FP8/FP4 Tensor Core paths on Blackwell GPUs would reduce decode latency overhead."
    },
    {
        "x": 0.01, "y": 0.02, "num": "03", "accent": "#5B8E94",
        "title": "Unquantized FP16 KV Cache",
        "p1": "Weight-only quantization compresses model parameters (~2.41 GB in NF4) while leaving the KV cache in 16-bit floating point.",
        "p2": "Beyond 16K–32K tokens (approaching Phi-3.5-mini's 128K limit), KV-cache memory overtakes weights as the primary bottleneck, requiring FP8/INT8 KV caching."
    },
    {
        "x": 0.51, "y": 0.02, "num": "04", "accent": "#D97706",
        "title": "Benchmark Scope & Long-Context Recall",
        "p1": "Utility evaluation covers zero-shot reasoning (ARC-Challenge) and short-window perplexity (WikiText-2, max_length = 2048).",
        "p2": "Quantization degradation often surfaces first on multi-step code/math generation or needle-in-a-haystack retrieval at extreme context lengths."
    },
]

card_w = 0.48
card_h = 0.45

for c in cards:
    x, y = c["x"], c["y"]
    # Card background
    ax.add_patch(FancyBboxPatch((x, y), card_w, card_h,
                                boxstyle="round,pad=0.005,rounding_size=0.02",
                                facecolor=C_CARD_BG, edgecolor=C_BORDER, linewidth=1.0, zorder=1))
    # Colored top accent bar
    ax.plot([x + 0.02, x + card_w - 0.02], [y + card_h - 0.005, y + card_h - 0.005],
            color=c["accent"], linewidth=4.0, solid_capstyle="round", zorder=2)

    # Numbered pill badge
    bx, by = x + 0.036, y + card_h - 0.068
    ax.add_patch(FancyBboxPatch((bx - 0.018, by - 0.024), 0.036, 0.048,
                                boxstyle="round,pad=0.003,rounding_size=0.012",
                                facecolor=c["accent"], edgecolor="none", zorder=2))
    ax.text(bx, by, c["num"], fontsize=9.5, fontweight="bold", color="white", ha="center", va="center", zorder=3)

    # Card title
    ax.text(x + 0.068, by, c["title"], fontsize=11.5, fontweight="bold", color=C_DARK, ha="left", va="center", zorder=2)

    # Body paragraphs (wrapped neatly)
    ax.text(x + 0.022, y + card_h - 0.13, c["p1"], fontsize=9.4, color=C_BODY,
            ha="left", va="top", wrap=True, linespacing=1.38,
            bbox=dict(boxstyle="square,pad=0", facecolor="none", edgecolor="none"),
            transform=ax.transAxes)
    ax.text(x + 0.022, y + card_h - 0.275, c["p2"], fontsize=9.4, color=C_BODY,
            ha="left", va="top", wrap=True, linespacing=1.38,
            bbox=dict(boxstyle="square,pad=0", facecolor="none", edgecolor="none"),
            transform=ax.transAxes)

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
plt.tight_layout(pad=0.2)
plt.savefig("slide11_limitations.png", dpi=300, bbox_inches="tight")
print("Saved slide11_limitations.png")