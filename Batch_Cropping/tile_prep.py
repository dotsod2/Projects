from pathlib import Path
import cv2
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 1. CONFIGURATION
# ==========================================
DATASET_DIR = Path("dataset_combined_512/dataset_combined_512")
SPLIT = "train"                     # "train", "val", or "test"
TILE_STEM = "batch2_2_250829_211523_893_tile_3"
OUTPUT_FILE = "dataset_tile_and_mask.png"

CLASSES = {
    0: ("Background",   (25, 25, 25)),     # Charcoal black
    1: ("Ground cover", (217, 130, 43)),   # Warm ochre / tan
    2: ("Vegetation",   (39, 174, 96)),    # Leaf green
}
IGNORE_COLOR = (160, 160, 160)

# ==========================================
# 2. FIND MATCHING IMAGE & MASK PAIR
# ==========================================
img_dir = DATASET_DIR / SPLIT / "images"
mask_dir = DATASET_DIR / SPLIT / "masks"

def find_matching_image(stem):
    for ext in (".png", ".jpg", ".jpeg"):
        candidate = img_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None

selected_img_path = None
selected_mask_path = None

if TILE_STEM is not None:
    selected_mask_path = mask_dir / f"{TILE_STEM}.png"
    selected_img_path = find_matching_image(TILE_STEM)
else:
    fallback_pair = None
    for m_path in sorted(mask_dir.glob("*.png")):
        i_path = find_matching_image(m_path.stem)
        if i_path is None:
            continue  # Skip masks whose matching image is missing

        if fallback_pair is None:
            fallback_pair = (i_path, m_path)

        m = cv2.imread(str(m_path), cv2.IMREAD_UNCHANGED)
        if m is None:
            continue
        vals = set(np.unique(m))
        if {0, 1, 2}.issubset(vals) and 255 not in vals:
            selected_img_path, selected_mask_path = i_path, m_path
            break

    if selected_img_path is None and fallback_pair is not None:
        selected_img_path, selected_mask_path = fallback_pair

if selected_img_path is None or not selected_img_path.exists():
    raise FileNotFoundError(
        f"No matching image-mask pairs found.\n"
        f"Checked images in: {img_dir.resolve()} ({len(list(img_dir.glob('*')))} files)\n"
        f"Checked masks in:  {mask_dir.resolve()} ({len(list(mask_dir.glob('*')))} files)"
    )

img_bgr = cv2.imread(str(selected_img_path))
if img_bgr is None:
    raise ValueError(f"Found image file, but OpenCV could not decode it (may be corrupted): {selected_img_path}")

img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
mask = cv2.imread(str(selected_mask_path), cv2.IMREAD_UNCHANGED)

# Colorize single-channel mask into RGB
color_mask = np.zeros((*mask.shape, 3), dtype=np.uint8)
for class_id, (_, rgb) in CLASSES.items():
    color_mask[mask == class_id] = rgb
if 255 in np.unique(mask):
    color_mask[mask == 255] = IGNORE_COLOR

# ==========================================
# 3. PLOT SIDE-BY-SIDE WITH LEGEND
# ==========================================
fig, axes = plt.subplots(1, 2, figsize=(10, 5.4), dpi=300)

axes[0].imshow(img_rgb)
axes[0].set_title("Input RGB Tile (512 × 512)", fontsize=13, fontweight="bold", pad=10)

axes[1].imshow(color_mask)
axes[1].set_title("Ground-Truth Mask", fontsize=13, fontweight="bold", pad=10)

for ax in axes:
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor("#CCCCCC")
        spine.set_linewidth(1.0)

legend_handles = [
    mpatches.Patch(
        facecolor=np.array(rgb) / 255.0,
        edgecolor="#555555",
        linewidth=0.8,
        label=f"{class_id}: {name}",
    )
    for class_id, (name, rgb) in CLASSES.items()
]
if 255 in np.unique(mask):
    legend_handles.append(
        mpatches.Patch(
            facecolor=np.array(IGNORE_COLOR) / 255.0,
            edgecolor="#555555",
            linewidth=0.8,
            label="255: Edge Padding (Ignore)",
        )
    )

fig.legend(
    handles=legend_handles,
    loc="lower center",
    ncol=len(legend_handles),
    frameon=True,
    facecolor="white",
    edgecolor="#CCCCCC",
    fontsize=11,
    bbox_to_anchor=(0.5, 0.02),
)

plt.tight_layout(rect=[0, 0.09, 1, 1])
plt.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight", facecolor="white")
plt.show()
print(f"Saved slide graphic using '{selected_img_path.name}' -> {OUTPUT_FILE}")