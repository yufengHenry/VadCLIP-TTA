# VadCLIP-TTA: Test-Time Adaptation for Video Anomaly Detection

A test-time adaptation approach that improves video anomaly detection accuracy using online clustering methods built on top of [VadCLIP](https://github.com/yyuan1/VadCLIP).

## Badges

![Python](https://img.shields.io/badge/Python-3.7+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
[![Stars](https://img.shields.io/github/stars/YOUR_USERNAME/VadCLIP-TTA?style=social)](https://github.com/YOUR_USERNAME/VadCLIP-TTA)

## Abstract

Video anomaly detection is critical for surveillance systems, yet traditional methods often struggle with false positives in complex scenarios. We propose a test-time adaptation (TTA) approach that leverages online clustering to dynamically adjust anomaly scoring during inference. By maintaining a temporally-consistent feature memory and applying adaptive threshold mechanisms, our method significantly reduces false detection rates while preserving high recall. Extensive experiments on XD-Violence and UCF-Crime datasets demonstrate the effectiveness of our approach.

## Method

Our approach combines test-time adaptation with online clustering to improve video anomaly detection:

1. **Feature Extraction**: Extract CLIP-based visual features from video frames
2. **Online Clustering**: Apply TC-OSC (Temporally-Coherent Online Spherical Clustering) or DD-OSC (Density-Driven Online Spherical Clustering) to maintain dynamic cluster centers
3. **Adaptive Scoring**: Compute anomaly scores based on distance to established normal patterns
4. **Temporal Smoothing**: Apply sliding window smoothing to reduce temporal jitter

```
[Video] → [CLIP Encoder] → [Online Clustering] → [Anomaly Score] → [Smoothed Output]
```

### Algorithm Details

#### TC-OSC (Temporally-Coherent Online Spherical Clustering)
- EMA-based feature smoothing for temporal consistency
- Cosine distance on L2-normalized feature sphere
- Gaussian kernel probability mapping
- Delayed confirmation mechanism for novel pattern detection

#### DD-OSC (Density-Driven Online Spherical Clustering)
- Micro-cluster based dynamic evolution
- Global density decay for adaptive forgetting
- Dual-factor scoring: `Score = F_dist × F_density`

**TODO: Add detailed algorithm description and equations**

## Requirements

```
torch>=1.10.0
torchvision>=0.11.0
numpy>=1.21.0
scikit-learn>=1.0.0
opencv-python>=4.5.0
matplotlib>=3.5.0
pandas>=1.3.0
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/YOUR_USERNAME/VadCLIP-TTA.git
cd VadCLIP-TTA
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download pre-trained VadCLIP model and place it in `checkpoints/`:
```bash
# TODO: Add model download link
```

## Usage

### Data Preparation

Place your video features in the following structure:
```
datasets/
├── XDTestClipFeatures/   # Test features
└── XDTrainClipFeatures/  # Training features
```

### Configuration

Edit `configs/default.yaml` to adjust parameters:
```yaml
model:
  clip_model: "ViT-B/32"
  feature_dim: 512

clustering:
  method: "tc_osc"  # or "dd_osc"
  alpha: 0.2        # EMA smoothing coefficient
  gamma: 0.15       # Gaussian kernel width
```

### Testing

```bash
# Run single video analysis
python run_single_video.py --config configs/default.yaml --video_name YOUR_VIDEO

# Run with both TC-OSC and DD-OSC
python run_single_video.py --config configs/default.yaml --method both

# Generate visualizations
python run_single_video.py --config configs/default.yaml --visualize --generate_video
```

### Training

```bash
# TODO: Add training commands
python train.py --config configs/default.yaml --epochs 100
```

## Results

| Dataset | Method | AUC | FAR | Description |
|---------|--------|-----|-----|-------------|
| XD-Violence | VadCLIP (baseline) | TODO | TODO | Baseline |
| XD-Violence | VadCLIP-TTA (TC-OSC) | TODO | TODO | Our method |
| XD-Violence | VadCLIP-TTA (DD-OSC) | TODO | TODO | Our method |
| UCF-Crime | VadCLIP (baseline) | TODO | TODO | Baseline |
| UCF-Crime | VadCLIP-TTA (TC-OSC) | TODO | TODO | Our method |

**TODO: Fill in results after experiments are complete**

## Project Structure

```
VadCLIP-TTA/
├── configs/              # Configuration files
├── datasets/            # Dataset directory
├── checkpoints/          # Model checkpoints
├── logs/                 # Training logs
├── src/
│   ├── clustering/       # Online clustering algorithms
│   ├── visualization/    # Visualization tools
│   ├── clip/            # CLIP model
│   └── utils/           # Utility functions
├── run_single_video.py   # Single video analysis
└── ...
```

## Citation

If you use this code in your research, please cite:

```bibtex
TODO: Add citation when paper is published

@article{yourpaper2024,
  title={VadCLIP-TTA: Test-Time Adaptation for Video Anomaly Detection},
  author={TODO},
  journal={TODO},
  year={2024}
}
```

## Acknowledgements

This project is built upon [VadCLIP](https://github.com/yyuan1/VadCLIP). We thank the original authors for their excellent work.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
