---
title: Industrial Surface Defect Detection
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12.12"
app_file: app.py
---

# Industrial Surface Defect Detection

A deep learning application for industrial surface
defect detection using semantic segmentation.

## Model architecture

- ConvNeXt-Tiny encoder
- Feature Pyramid Network decoder
- C3 and E5 weighted ensemble (70:30)
- Four-way test-time augmentation
- Class-specific thresholding
- Connected component filtering

## Performance

Kaggle public leaderboard score: 0.71359

## Usage

1. Upload an industrial surface image of size 800 × 128 pixels.
2. Click Detect defects.
3. View the segmentation overlay, defect summary
   and individual segmentation masks.

## Defect categories

- Defect A — Red
- Defect B — Yellow
- Defect C — Blue
- Defect D — Green

## Deployment

Hugging Face Spaces using Gradio and ZeroGPU.

Developed as part of the DLGenAI project.

For research and educational purposes.
