# NeuralInspec - Deep Learning for Automated Quality & Safety Inspection

A CNN-based computer vision system that detects image forgery (splicing, copy-move, inpainting) in financial and industrial documents, providing pixel-level localization of tampered regions with confidence scoring.

**Tech Stack:** Python, PyTorch, torchvision, OpenCV, Albumentations, EfficientNet / ResNet, ONNX, FastAPI, Docker

---

## Project Structure

```
quality_inspection/
├── config/
│   └── config.yaml              # Model architecture, training hyperparameters, data paths
├── data/
│   ├── raw/                     # Original document images and authenticity labels
│   └── processed/               # Resized, normalized, and augmented image tensors
├── src/
│   ├── preprocessing/
│   │   ├── image_processor.py   # Resize, normalize, convert to ELA (Error Level Analysis)
│   │   └── augmentation.py      # Albumentations augmentation pipelines for training
│   ├── detection/
│   │   ├── model.py             # CNN architecture definition (EfficientNet backbone + head)
│   │   ├── predictor.py         # Inference pipeline with heatmap/mask generation
│   │   └── evaluator.py         # F1, pixel accuracy, AUC-ROC for detection quality
│   ├── training/
│   │   ├── trainer.py           # Training loop, optimizer, scheduler, checkpoint logic
│   │   └── callbacks.py         # Early stopping, LR scheduling, metric logging callbacks
│   └── utils/
│       └── helpers.py           # Visualization helpers, ONNX export, config loader
├── models/                      # Saved .pt checkpoints and exported .onnx models
├── notebooks/                   # ELA analysis, dataset exploration, result visualization
└── requirements.txt
```

## Modules Overview

| Module | Responsibility |
|--------|---------------|
| `preprocessing/image_processor` | Applies ELA, resizing, and normalization to input images |
| `preprocessing/augmentation` | Defines train/val augmentation pipelines via Albumentations |
| `detection/model` | Defines EfficientNet-based forgery classification + localization head |
| `detection/predictor` | Runs inference and generates Grad-CAM heatmaps over suspect regions |
| `detection/evaluator` | Computes detection metrics and generates evaluation reports |
| `training/trainer` | Manages the full training loop with gradient clipping and checkpointing |
| `training/callbacks` | Pluggable callbacks for early stopping and learning rate scheduling |
