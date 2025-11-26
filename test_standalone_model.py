"""
STANDALONE MODEL TESTING SCRIPT
Load trained UNet model and run inference

Usage:
    python test_standalone_model.py --checkpoint path/to/model.pth --image path/to/image.jpg
    python test_standalone_model.py --checkpoint path/to/model.pth --test_dir path/to/test/data
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
import argparse
import os
from pathlib import Path
import matplotlib.pyplot as plt
import albumentations as A
from albumentations.pytorch import ToTensorV2

# ============================================================================
# UNET ARCHITECTURE (must match training)
# ============================================================================

class DoubleConv(nn.Module):
    """Double Convolution Block"""
    def __init__(self, in_channels, out_channels, mid_channels=None, dropout=0.0):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels

        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """Downsampling Block"""
    def __init__(self, in_channels, out_channels, dropout=0.0):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels, dropout=dropout)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upsampling Block"""
    def __init__(self, in_channels, out_channels, bilinear=True, dropout=0.0):
        super().__init__()

        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.reduce_channels = nn.Conv2d(in_channels, in_channels // 2, kernel_size=1)
            self.conv = DoubleConv(in_channels, out_channels, dropout=dropout)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels, dropout=dropout)

    def forward(self, x1, x2):
        x1 = self.up(x1)

        if hasattr(self, 'reduce_channels'):
            x1 = self.reduce_channels(x1)

        # Handle size mismatch
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])

        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """UNet Architecture"""
    def __init__(self, in_channels=3, out_channels=1, init_features=64, dropout=0.0):
        super(UNet, self).__init__()

        # Encoder
        self.inc = DoubleConv(in_channels, init_features, dropout=dropout)
        self.down1 = Down(init_features, init_features * 2, dropout=dropout)
        self.down2 = Down(init_features * 2, init_features * 4, dropout=dropout)
        self.down3 = Down(init_features * 4, init_features * 8, dropout=dropout)
        self.down4 = Down(init_features * 8, init_features * 16, dropout=dropout)

        # Decoder
        self.up1 = Up(init_features * 16, init_features * 8, True, dropout=dropout)
        self.up2 = Up(init_features * 8, init_features * 4, True, dropout=dropout)
        self.up3 = Up(init_features * 4, init_features * 2, True, dropout=dropout)
        self.up4 = Up(init_features * 2, init_features, True, dropout=dropout)

        # Output
        self.outc = nn.Conv2d(init_features, out_channels, kernel_size=1)

    def forward(self, x):
        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Decoder
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        logits = self.outc(x)
        return logits


# ============================================================================
# MODEL LOADING
# ============================================================================

def load_model(checkpoint_path, device='cuda'):
    """
    Load trained UNet model from checkpoint

    Args:
        checkpoint_path: Path to .pth checkpoint file
        device: 'cuda' or 'cpu'

    Returns:
        model: Loaded UNet model in eval mode
        checkpoint: Full checkpoint dict (contains metadata)
    """
    print(f"Loading model from: {checkpoint_path}")

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Create model (architecture must match training)
    model = UNet(
        in_channels=3,
        out_channels=1,
        init_features=64,
        dropout=0.2  # Dropout is disabled in eval mode anyway
    ).to(device)

    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Print model info
    print(f"✅ Model loaded successfully!")
    print(f"   Epoch: {checkpoint['epoch'] + 1}")
    print(f"   Val Loss: {checkpoint['val_loss']:.4f}")
    print(f"   Val Dice: {checkpoint['metrics']['dice_coefficient']:.4f}")

    return model, checkpoint


# ============================================================================
# INFERENCE FUNCTIONS
# ============================================================================

def preprocess_image(image_path, image_size=(512, 512), mean=None, std=None):
    """
    Preprocess single image for inference

    Args:
        image_path: Path to input image
        image_size: Target size (H, W)
        mean: Normalization mean [R, G, B]
        std: Normalization std [R, G, B]

    Returns:
        image_tensor: Preprocessed image tensor (1, 3, H, W)
        original_image: Original PIL image for visualization
    """
    # Default to ImageNet normalization if not specified
    if mean is None:
        mean = [0.485, 0.456, 0.406]
    if std is None:
        std = [0.229, 0.224, 0.225]

    # Load image
    image = Image.open(image_path).convert('RGB')
    original_image = image.copy()
    image_np = np.array(image)

    # Preprocessing pipeline
    transform = A.Compose([
        A.Resize(height=image_size[0], width=image_size[1]),
        A.Normalize(mean=mean, std=std),
        ToTensorV2()
    ])

    # Apply transforms
    transformed = transform(image=image_np)
    image_tensor = transformed['image'].unsqueeze(0)  # Add batch dimension

    return image_tensor, original_image


@torch.no_grad()
def predict_single_image(model, image_path, device='cuda', threshold=0.5):
    """
    Run inference on a single image

    Args:
        model: Loaded UNet model
        image_path: Path to input image
        device: 'cuda' or 'cpu'
        threshold: Binary threshold for mask

    Returns:
        pred_mask: Predicted binary mask (H, W) numpy array
        pred_prob: Prediction probabilities (H, W) numpy array
    """
    # Preprocess
    image_tensor, _ = preprocess_image(image_path)
    image_tensor = image_tensor.to(device)

    # Predict
    model.eval()
    output = model(image_tensor)
    pred_prob = torch.sigmoid(output).cpu().squeeze().numpy()
    pred_mask = (pred_prob > threshold).astype(np.uint8)

    return pred_mask, pred_prob


def visualize_prediction(image_path, pred_mask, pred_prob, save_path=None):
    """
    Visualize prediction results

    Args:
        image_path: Path to original image
        pred_mask: Predicted binary mask
        pred_prob: Prediction probabilities
        save_path: Optional path to save visualization
    """
    # Load original image
    image = Image.open(image_path).convert('RGB')

    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Original image
    axes[0].imshow(image)
    axes[0].set_title('Original Image')
    axes[0].axis('off')

    # Prediction probability
    axes[1].imshow(pred_prob, cmap='jet', vmin=0, vmax=1)
    axes[1].set_title('Prediction Probability')
    axes[1].axis('off')

    # Binary mask
    axes[2].imshow(pred_mask, cmap='gray')
    axes[2].set_title('Binary Mask (threshold=0.5)')
    axes[2].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to: {save_path}")

    plt.show()


# ============================================================================
# BATCH EVALUATION
# ============================================================================

@torch.no_grad()
def evaluate_directory(model, images_dir, masks_dir=None, device='cuda', threshold=0.5):
    """
    Evaluate model on a directory of images

    Args:
        model: Loaded UNet model
        images_dir: Directory containing test images
        masks_dir: Optional directory containing ground truth masks
        device: 'cuda' or 'cpu'
        threshold: Binary threshold

    Returns:
        results: Dictionary with evaluation metrics
    """
    model.eval()

    # Get image files
    image_files = sorted([f for f in os.listdir(images_dir) if f.endswith(('.jpg', '.png'))])

    if len(image_files) == 0:
        print(f"❌ No images found in {images_dir}")
        return None

    print(f"Found {len(image_files)} images")

    total_dice = 0.0
    total_iou = 0.0
    n_samples = 0

    for img_file in image_files:
        # Predict
        img_path = os.path.join(images_dir, img_file)
        pred_mask, pred_prob = predict_single_image(model, img_path, device, threshold)

        # If ground truth available, compute metrics
        if masks_dir:
            mask_file = img_file.replace('.jpg', '_Segmentation.png')
            mask_path = os.path.join(masks_dir, mask_file)

            if os.path.exists(mask_path):
                gt_mask = Image.open(mask_path).convert('L')
                gt_mask = np.array(gt_mask.resize((512, 512)))
                gt_mask = (gt_mask > 127).astype(np.uint8)

                # Compute Dice
                intersection = (pred_mask * gt_mask).sum()
                dice = (2.0 * intersection) / (pred_mask.sum() + gt_mask.sum() + 1e-6)

                # Compute IoU
                union = pred_mask.sum() + gt_mask.sum() - intersection
                iou = intersection / (union + 1e-6)

                total_dice += dice
                total_iou += iou
                n_samples += 1

    if n_samples > 0:
        results = {
            'dice': total_dice / n_samples,
            'iou': total_iou / n_samples,
            'n_samples': n_samples
        }

        print(f"\n📊 Evaluation Results:")
        print(f"   Samples: {n_samples}")
        print(f"   Dice: {results['dice']:.4f} ({results['dice']*100:.2f}%)")
        print(f"   IoU: {results['iou']:.4f} ({results['iou']*100:.2f}%)")

        return results
    else:
        print("⚠️  No ground truth masks found, skipping metrics")
        return None


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Test trained UNet model')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint (.pth file)')
    parser.add_argument('--image', type=str, default=None,
                       help='Path to single image for inference')
    parser.add_argument('--images_dir', type=str, default=None,
                       help='Directory of images for batch evaluation')
    parser.add_argument('--masks_dir', type=str, default=None,
                       help='Directory of ground truth masks (optional)')
    parser.add_argument('--output', type=str, default='prediction.png',
                       help='Output path for visualization')
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu'], help='Device to use')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='Binary threshold for mask')

    args = parser.parse_args()

    # Check device
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("⚠️  CUDA not available, using CPU")
        args.device = 'cpu'

    # Load model
    model, checkpoint = load_model(args.checkpoint, args.device)

    # Single image inference
    if args.image:
        print(f"\n🖼️  Processing image: {args.image}")
        pred_mask, pred_prob = predict_single_image(
            model, args.image, args.device, args.threshold
        )
        visualize_prediction(args.image, pred_mask, pred_prob, args.output)

    # Batch evaluation
    elif args.images_dir:
        print(f"\n📁 Evaluating directory: {args.images_dir}")
        results = evaluate_directory(
            model, args.images_dir, args.masks_dir, args.device, args.threshold
        )

    else:
        print("❌ Please specify either --image or --images_dir")
        return


if __name__ == '__main__':
    main()
