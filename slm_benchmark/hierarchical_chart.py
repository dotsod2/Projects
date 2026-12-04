import matplotlib.pyplot as plt
import matplotlib.patches as patches

# --- 1. Color Scheme (Matching Your Slide Theme) ---
BG_COLOR = "#FFFFFF"
LINE_COLOR = "#94A3B8"
TITLE_COLOR = "#1B2E3C"

LEVEL_STYLES = {
    0: {"fill": "#A3C6A9", "text": "#1B2E3C", "border": "#A3C6A9"},  # Sage Green
    1: {"fill": "#85A8AF", "text": "#1B2E3C", "border": "#85A8AF"},  # Slate Blue-Gray
    2: {"fill": "#E57353", "text": "#FFFFFF", "border": "#E57353"},  # Terracotta Orange
    3: {"fill": "#F1F5F9", "text": "#1B2E3C", "border": "#CBD5E1"},  # Soft Off-White
}

# --- 2. Node Definitions (17.5 wide x 7.5 tall coordinate grid) ---
NODES = {
    # Level 0
    "plot":        {"text": "Plot", "lvl": 0, "pos": (9.075, 5.95), "size": (2.2, 0.70)},

    # Level 1 (Width = 2.9)
    "veg":         {"text": "Vegetation",   "lvl": 1, "pos": (5.40,  4.55), "size": (2.4, 0.70)},
    "ground":      {"text": "Ground cover", "lvl": 1, "pos": (12.75, 4.55), "size": (2.4, 0.70)},

    # Level 2
    "shrub":       {"text": "Shrub",     "lvl": 2, "pos": (2.60,  3.05), "size": (1.8, 0.65)},
    "forb":        {"text": "Forb",      "lvl": 2, "pos": (5.40,  3.05), "size": (1.6, 0.65)},
    "grass":       {"text": "Grass",     "lvl": 2, "pos": (8.20,  3.05), "size": (1.8, 0.65)},
    "soil":        {"text": "Bare soil", "lvl": 2, "pos": (11.25, 3.05), "size": (1.7, 0.65)},
    "litter":      {"text": "Litter",    "lvl": 2, "pos": (14.25, 3.05), "size": (1.8, 0.65)},

    # Level 3 (~8% wider; 0.30 sibling gaps, 0.55 group gaps, 0.50 outer margins)
    "sage":        {"text": "Sagebrush",              "lvl": 3, "pos": (1.425, 1.25), "size": (1.5, 1)},
    "other_sh":    {"text": "Other shrubs",           "lvl": 3, "pos": (3.775, 1.25), "size": (1.5, 1)},
    "inv_grass":   {"text": "Invasive Annual\nGrass", "lvl": 3, "pos": (6.75,  1.25), "size": (2, 1)},
    "nat_grass":   {"text": "Native bunch\ngrass",    "lvl": 3, "pos": (9.65,  1.25), "size": (2, 1)},
    "coarse":      {"text": "Coarse Woody\nDebris",   "lvl": 3, "pos": (12.80, 1.25), "size": (2, 1)},
    "herb_litter": {"text": "Herbaceous\nlitter",     "lvl": 3, "pos": (15.70, 1.25), "size": (2, 1)},
}

EDGES = {
    "plot":   ["veg", "ground"],
    "veg":    ["shrub", "forb", "grass"],
    "ground": ["soil", "litter"],
    "shrub":  ["sage", "other_sh"],
    "grass":  ["inv_grass", "nat_grass"],
    "litter": ["coarse", "herb_litter"],
}

def add_fitted_text(ax, fig, x, y, text, box_w, box_h, max_fs, min_fs=6.0, pad_ratio=0.84, **kwargs):
    """Places text centered at (x, y) and shrinks font size until it fits inside the box."""
    txt = ax.text(x, y, text, ha="center", va="center", fontsize=max_fs, **kwargs)

    p0 = ax.transData.transform((x - box_w / 2, y - box_h / 2))
    p1 = ax.transData.transform((x + box_w / 2, y + box_h / 2))
    max_px_w = (p1[0] - p0[0]) * pad_ratio
    max_px_h = (p1[1] - p0[1]) * pad_ratio

    renderer = fig.canvas.get_renderer()
    fs = max_fs
    while fs > min_fs:
        bbox = txt.get_window_extent(renderer=renderer)
        if bbox.width <= max_px_w and bbox.height <= max_px_h:
            break
        fs -= 0.5
        txt.set_fontsize(fs)

    return txt

# --- 3. Render Chart ---
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]

fig, ax = plt.subplots(figsize=(17.5, 7.5), dpi=300)
fig.patch.set_facecolor(BG_COLOR)
ax.set_facecolor(BG_COLOR)
ax.set_xlim(0, 17.5)
ax.set_ylim(0, 7.5)
ax.set_aspect("equal")
ax.axis("off")

plt.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
fig.canvas.draw()

# Draw orthogonal connectors from exact box edges
for parent_id, child_ids in EDGES.items():
    px, py = NODES[parent_id]["pos"]
    _, ph = NODES[parent_id]["size"]
    p_bottom = py - ph / 2

    first_child = NODES[child_ids[0]]
    c_top = first_child["pos"][1] + first_child["size"][1] / 2
    mid_y = (p_bottom + c_top) / 2

    ax.plot([px, px], [p_bottom, mid_y], color=LINE_COLOR, linewidth=1.8, zorder=1)
    child_xs = [NODES[cid]["pos"][0] for cid in child_ids]
    ax.plot([min(child_xs), max(child_xs)], [mid_y, mid_y], color=LINE_COLOR, linewidth=1.8, zorder=1)

    for cid in child_ids:
        cx, cy = NODES[cid]["pos"]
        _, ch = NODES[cid]["size"]
        ax.plot([cx, cx], [mid_y, cy + ch / 2], color=LINE_COLOR, linewidth=1.8, zorder=1)

# Draw rounded boxes and auto-fitted text
for node in NODES.values():
    x, y = node["pos"]
    w, h = node["size"]
    style = LEVEL_STYLES[node["lvl"]]

    box = patches.FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0,rounding_size=0.12",
        facecolor=style["fill"],
        edgecolor=style["border"],
        linewidth=1.5,
        zorder=2
    )
    ax.add_patch(box)

    add_fitted_text(
        ax, fig, x, y, node["text"], w, h,
        max_fs=16 if node["lvl"] < 3 else 14.0,
        fontweight="bold" if node["lvl"] < 3 else "medium",
        color=style["text"],
        linespacing=1.25,
        zorder=3
    )
plt.savefig("segmentation_chart.png", dpi=300, facecolor=BG_COLOR)
plt.show()