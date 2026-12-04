import os
import json
import argparse
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp
from torchmetrics.classification import MulticlassJaccardIndex

# Use non-interactive backend on headless Linux servers/SSH sessions
import matplotlib
if not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# ==========================================
# 1. CONSTANTS & TRANSFORMS
# ==========================================
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VALID_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def get_transforms(is_train=True):
    if is_train:
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, p=0.3),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ])
    return A.Compose([
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


# ==========================================
# 2. DATASET
# ==========================================
class SegmentationDataset(Dataset):
    def __init__(self, split_dir, transform=None):
        self.img_dir = os.path.join(split_dir, "images")
        self.mask_dir = os.path.join(split_dir, "masks")
        self.filenames = sorted(
            f for f in os.listdir(self.img_dir)
            if os.path.splitext(f)[1].lower() in VALID_EXTS
        )
        self.transform = transform

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        img_path = os.path.join(self.img_dir, fname)
        mask_path = os.path.join(self.mask_dir, fname)

        bgr = cv2.imread(img_path)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read image: {img_path}")
        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Failed to read mask: {mask_path}")

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"].long()

        return image, mask


# ==========================================
# 3. MODEL BUILDER
# ==========================================
def build_model(arch_name, num_classes, pretrained=True):
    arch = arch_name.lower()
    weights = "imagenet" if pretrained else None
    if arch == "unet":
        return smp.Unet(encoder_name="resnet34", encoder_weights=weights, in_channels=3, classes=num_classes)
    elif arch == "deeplab":
        return smp.DeepLabV3Plus(encoder_name="resnet50", encoder_weights=weights, in_channels=3, classes=num_classes)
    elif arch == "segformer":
        return smp.Segformer(encoder_name="mit_b2", encoder_weights=weights, in_channels=3, classes=num_classes)
    raise ValueError(f"Unknown architecture: {arch_name}")


# ==========================================
# 4. TRAINING LOOP
# ==========================================
def train(args, class_map, device):
    num_classes = len(class_map)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    save_path = os.path.join(args.checkpoint_dir, f"best_{args.arch}.pth")

    train_ds = SegmentationDataset(os.path.join(args.dataset_dir, "train"), transform=get_transforms(is_train=True))
    val_ds = SegmentationDataset(os.path.join(args.dataset_dir, "val"), transform=get_transforms(is_train=False))

    use_cuda = device.type == "cuda"
    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": use_cuda,
        "persistent_workers": args.num_workers > 0,
    }

    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)

    model = build_model(args.arch, num_classes, pretrained=True).to(device)

    ce_loss = nn.CrossEntropyLoss(ignore_index=255)
    dice_loss = smp.losses.DiceLoss(mode="multiclass", ignore_index=255)

    def criterion(preds, targets):
        return 0.5 * ce_loss(preds, targets) + 0.5 * dice_loss(preds, targets)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    iou_metric = MulticlassJaccardIndex(num_classes=num_classes, ignore_index=255).to(device)

    best_val_iou = 0.0
    print(f"Training {args.arch.upper()} on {device} ({torch.cuda.get_device_name(0) if use_cuda else 'CPU'})")
    print(f"Train tiles: {len(train_ds)} | Val tiles: {len(val_ds)} | Batch size: {args.batch_size} | Workers: {args.num_workers}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0

        for images, masks in train_loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_cuda):
                logits = model(images)
                loss = criterion(logits, masks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()

        scheduler.step()

        # Validation
        model.eval()
        iou_metric.reset()
        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_cuda):
                    logits = model(images)
                preds = torch.argmax(logits, dim=1)
                iou_metric.update(preds, masks)

        val_miou = iou_metric.compute().item()
        print(f"[{args.arch.upper()}] Epoch {epoch:02d}/{args.epochs} | Loss: {train_loss / len(train_loader):.4f} | Val mIoU: {val_miou:.4f}")

        if val_miou > best_val_iou:
            best_val_iou = val_miou
            torch.save(model.state_dict(), save_path)
            print(f"  --> Saved new best model ({save_path})")

    return save_path


# ==========================================
# 5. SLIDING-WINDOW INFERENCE & OVERLAY
# ==========================================
def predict_full_image(image_rgb, model, num_classes, device, tile_size=512, stride=384):
    orig_h, orig_w = image_rgb.shape[:2]

    pad_h = max(0, tile_size - orig_h)
    pad_w = max(0, tile_size - orig_w)
    if pad_h > 0 or pad_w > 0:
        image_rgb = cv2.copyMakeBorder(image_rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)

    h, w = image_rgb.shape[:2]
    prob_sum = np.zeros((num_classes, h, w), dtype=np.float32)
    count_map = np.zeros((h, w), dtype=np.float32)

    y_starts = sorted(set(list(range(0, h - tile_size + 1, stride)) + [h - tile_size]))
    x_starts = sorted(set(list(range(0, w - tile_size + 1, stride)) + [w - tile_size]))

    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    use_cuda = device.type == "cuda"

    with torch.no_grad():
        for y1 in y_starts:
            for x1 in x_starts:
                y2, x2 = y1 + tile_size, x1 + tile_size
                tile = image_rgb[y1:y2, x1:x2].astype(np.float32) / 255.0
                tile = (tile - mean) / std

                tensor = torch.from_numpy(tile.transpose(2, 0, 1)).unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", enabled=use_cuda):
                    logits = model(tensor)
                    probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()

                prob_sum[:, y1:y2, x1:x2] += probs
                count_map[y1:y2, x1:x2] += 1.0

    avg_probs = prob_sum / np.maximum(count_map[None, :, :], 1e-6)
    pred_mask = np.argmax(avg_probs, axis=0).astype(np.uint8)
    return pred_mask[:orig_h, :orig_w]


def run_inference(args, class_map, device):
    num_classes = len(class_map)
    os.makedirs(args.output_dir, exist_ok=True)

    checkpoint_path = args.checkpoint or os.path.join(args.checkpoint_dir, f"best_{args.arch}.pth")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # Default to the first test image if --image is not provided
    image_path = args.image
    if image_path is None:
        test_img_dir = os.path.join(args.dataset_dir, "test", "images")
        test_imgs = sorted(f for f in os.listdir(test_img_dir) if os.path.splitext(f)[1].lower() in VALID_EXTS)
        if not test_imgs:
            raise FileNotFoundError(f"No test images found in {test_img_dir}")
        image_path = os.path.join(test_img_dir, test_imgs[0])

    model = build_model(args.arch, num_classes, pretrained=False).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.eval()

    bgr = cv2.imread(image_path)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image at {image_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    pred_mask = predict_full_image(
        rgb, model, num_classes=num_classes, device=device, tile_size=args.tile_size, stride=args.stride
    )

    base_name = os.path.splitext(os.path.basename(image_path))[0]
    mask_out_path = os.path.join(args.output_dir, f"{base_name}_{args.arch}_mask.png")
    cv2.imwrite(mask_out_path, pred_mask)

    # Keep class 0 transparent only if class 0 is actually "background"
    has_bg_class = class_map.get("0", "").lower() == "background"
    start_cid = 1 if has_bg_class else 0

    cmap = plt.get_cmap("tab10")
    color_mask = np.zeros_like(rgb, dtype=np.uint8)
    legend_patches = []

    for idx, cid in enumerate(range(start_cid, num_classes)):
        rgb_color = (np.array(cmap(idx % 10)[:3]) * 255).astype(np.uint8)
        color_mask[pred_mask == cid] = rgb_color
        legend_patches.append(mpatches.Patch(color=rgb_color / 255.0, label=f"{cid}: {class_map[str(cid)]}"))

    overlay = rgb.copy()
    fg = (pred_mask > 0) if has_bg_class else np.ones_like(pred_mask, dtype=bool)
    overlay[fg] = cv2.addWeighted(rgb[fg], 0.55, color_mask[fg], 0.45, 0)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    axes[0].imshow(rgb)
    axes[0].set_title("Original Image")
    axes[1].imshow(pred_mask, vmin=0, vmax=num_classes - 1, cmap="tab10")
    axes[1].set_title(f"{args.arch.upper()} Predicted Mask")
    axes[2].imshow(overlay)
    axes[2].set_title(f"{args.arch.upper()} Overlay")
    if legend_patches:
        axes[2].legend(handles=legend_patches, loc="upper right", framealpha=0.85)

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    vis_path = os.path.join(args.output_dir, f"{base_name}_{args.arch}_overlay.png")
    plt.savefig(vis_path, dpi=200)
    plt.close(fig)

    total_pixels = pred_mask.size
    print(f"\nSaved mask to:    {mask_out_path}")
    print(f"Saved overlay to: {vis_path}")
    for cid in range(num_classes):
        pct = 100.0 * np.sum(pred_mask == cid) / total_pixels
        print(f"  Class {cid} ({class_map[str(cid)]}): {pct:.2f}% of image")


# ==========================================
# 6. CLI ENTRYPOINT
# ==========================================
def main():
    default_workers = min(8, os.cpu_count() or 4)

    parser = argparse.ArgumentParser(description="Local Linux UAV Segmentation Training & Inference")
    parser.add_argument("--mode", choices=["train", "predict", "both"], default="both")
    parser.add_argument("--arch", choices=["unet", "deeplab", "segformer"], default="deeplab")
    parser.add_argument("--dataset-dir", default="./dataset_cropped_512", help="Path to tiled dataset directory")
    parser.add_argument("--checkpoint-dir", default="./checkpoints", help="Directory to save model weights")
    parser.add_argument("--output-dir", default="./predictions", help="Directory to save inference overlays")
    parser.add_argument("--checkpoint", default=None, help="Specific .pth file for predict mode")
    parser.add_argument("--image", default=None, help="Specific image path for predict mode")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=default_workers)
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--stride", type=int, default=384)
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True  # Speeds up fixed 512x512 conv kernels
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    class_map_path = os.path.join(args.dataset_dir, "class_map.json")
    with open(class_map_path, "r", encoding="utf-8") as f:
        class_map = json.load(f)
    print(f"Loaded {len(class_map)} classes from {class_map_path}: {class_map}")

    if args.mode in ("train", "both"):
        train(args, class_map, device)
    if args.mode in ("predict", "both"):
        run_inference(args, class_map, device)


if __name__ == "__main__":
    main()