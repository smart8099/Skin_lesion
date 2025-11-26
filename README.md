# Skin Lesion Segmentation with Deep Learning

Automated melanoma and skin lesion boundary detection using UNet architecture on the ISIC 2016 Challenge dataset.

## 📊 Performance

| Metric | Score |
|--------|-------|
| **Dice Coefficient** | 86.00% |
| **IoU (Jaccard)** | 76.52% |
| **Pixel Accuracy** | 92.91% |
| **Precision** | 87.82% |
| **Recall** | 86.88% |

## 🔬 Highlights

- **UNet architecture** with 29M parameters
- **Combined Dice + BCE Loss** (70/30 weighting)
- Custom normalization for dermoscopic images
- Excellent generalization (1.68% validation-test gap)
- Fast inference: ~5ms per image
- Publication-quality results competitive with ISIC 2016 challenge winners

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/yourusername/skin-lesion-segmentation.git
cd skin-lesion-segmentation

# Create virtual environment with uv
uv venv --python 3.12
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
uv sync
```

### Dataset Setup

1. Download ISIC 2016 Challenge dataset:
   - [Training Data](https://challenge.isic-archive.com/data/#2016)
   - [Training Ground Truth](https://challenge.isic-archive.com/data/#2016)
   - [Test Data](https://challenge.isic-archive.com/data/#2016)
   - [Test Ground Truth](https://challenge.isic-archive.com/data/#2016)

2. Place all 4 ZIP files in the project root directory

3. Run data preparation notebook:
   ```bash
   jupyter notebook create_tranining_data.ipynb
   ```

### Usage

#### Training (Google Colab Recommended)

```bash
# Upload 'Skin Lesion Project.ipynb' to Google Colab
# Follow notebook instructions to train model
```

#### Inference

```bash
# Single image
python test_standalone_model.py \
    --checkpoint best_model_epoch141_dice87.68.pth \
    --image path/to/image.jpg \
    --output prediction.png

# Batch evaluation
python test_standalone_model.py \
    --checkpoint best_model_epoch141_dice87.68.pth \
    --images_dir data/test/images \
    --masks_dir data/test/masks
```

#### Evaluation & Visualization

```bash
# Run evaluation notebook for detailed metrics and visualizations
jupyter notebook test_model_inference.ipynb
```

## 📁 Project Structure

```
phd_project/
├── data/                                    # Organized dataset (created by notebook)
│   ├── train/                              # 720 images
│   ├── val/                                # 180 images
│   └── test/                               # 379 images
├── Skin Lesion Project.ipynb               # Training notebook (Google Colab)
├── create_tranining_data.ipynb             # Data preparation
├── test_model_inference.ipynb              # Evaluation & visualization
├── test_standalone_model.py                # Standalone inference script
├── best_model_epoch141_dice87.68.pth       # Trained model checkpoint
├── pyproject.toml                          # Dependencies
├── uv.lock                                 # Locked dependencies
├── REPORT.md                               # Comprehensive project report
└── README.md                               # This file
```

## 🏗️ Model Architecture

**UNet** - Fully Convolutional Neural Network

```
Input (3, 512, 512)
        ↓
   Encoder Path
64 → 128 → 256 → 512 → 1024
        ↓
   Bottleneck
        ↓
   Decoder Path
1024 → 512 → 256 → 128 → 64
        ↓
Output (1, 512, 512)
```

**Key Components:**
- Skip connections for precise localization
- Batch normalization for training stability
- Dropout (0.2) for regularization
- Bilinear upsampling in decoder

## 🎯 Loss Function

**Combined Loss:**
```python
L_total = 0.7 × L_dice + 0.3 × L_bce
```

- **Dice Loss (70%)**: Handles class imbalance, optimizes segmentation metric
- **BCE Loss (30%)**: Provides stable gradients, sharpens boundaries

## 📊 Dataset

**ISIC 2016 Challenge**
- Training: 900 images → 720 train + 180 validation
- Test: 379 images (official test set)
- Total: 1,279 dermoscopic images with ground truth masks

**Data Split:**
- Train: 56.3% (720 images)
- Validation: 14.1% (180 images)
- Test: 29.6% (379 images)

**Preprocessing:**
- Resize to 512×512
- Custom normalization: `mean=[0.724, 0.619, 0.567]`, `std=[0.164, 0.171, 0.192]`
- Augmentation: Flips, rotations, elastic transforms, color jittering

## 🔧 Training Configuration

```python
Optimizer: AdamW
Learning Rate: 0.001 (cosine decay)
Batch Size: 8
Epochs: 141 (early stopping)
GPU: Tesla T4
Training Time: ~6-7 hours
```

## 📈 Results

### Test Set Performance (379 images)

- **Dice Coefficient:** 86.00%
- **IoU (Jaccard):** 76.52%
- **Pixel Accuracy:** 92.91%
- **Precision:** 87.82%
- **Recall:** 86.88%

### Comparison with ISIC 2016 Challenge

| Rank | Method | Dice |
|------|--------|------|
| 1st | Deep learning ensemble | ~89% |
| 2nd | FCN variants | ~87% |
| **Ours** | **UNet + Combined Loss** | **86%** |
| 3rd | Traditional ML | ~85% |

## 🔬 Requirements

**Core Dependencies:**
- Python 3.9-3.12
- PyTorch 2.0-2.3
- torchvision 0.15-0.18
- numpy < 2.0
- albumentations >= 1.3.0
- pillow >= 10.0.0
- matplotlib >= 3.7.0

**Hardware:**
- GPU: 8GB+ VRAM (Tesla T4, RTX 2070, or better)
- RAM: 16GB+
- Storage: 10GB (dataset + model)


## 🙏 Acknowledgments
Dr. Pengfei Gu and Dr. Haoteng Tang (Professors, UTRGV Computer Science Department)

- **Dataset:** International Skin Imaging Collaboration (ISIC)
- **ISIC 2016 Challenge** organizers
- **PyTorch** and **Albumentations** teams
- Google Colab for free GPU access

## 📚 Documentation

For detailed information, see:
- **[REPORT.md](REPORT.md)** - Comprehensive project report (60+ pages)
  - Detailed methodology
  - Complete results analysis
  - Loss function deep dive
  - Clinical implications
  - Future work

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Contact

For questions or collaboration:
- **Email:** abdulbasitm810@gmail.com

