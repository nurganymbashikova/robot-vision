# Surgical Segmentation Reliability Experiment

## Research Objective

Investigate the reliability of surgical scene segmentation
under realistic smoke and blood contamination.

## Dataset

Dataset: SISVE

- Training: 3141 images
- Validation: 676 images
- Testing: 693 images
- Total original images: 4510
- Independent test surgical cases: 6
- Image-level split overlap: 0
- Train/test case-level overlap: 0
- Validation/test case-level overlap: 0

## Model

- SurgeNetDINO
- DINOv3 ViT-L/16 backbone
- EoMT segmentation architecture
- 314 million trainable parameters
- 32 segmentation classes
- Input training resolution: 336 x 336
- Batch size: 4
- Learning rate: 0.0001
- Training epochs: 10
- Mixed precision: FP16
- Robust degradation training: disabled
- Final reported validation mIoU: 73.0%

## Experimental Design

The same 693 test images were evaluated under:

1. Clean
2. Mild smoke
3. Moderate smoke
4. Severe smoke
5. Mild blood
6. Moderate blood
7. Severe blood

Total inference samples: 4851.

Model weights remained fixed during inference.

## Reproduction

From the repository root:

python experiments/evaluate_reliability.py --output results/reliability

The trained checkpoint and processed datasets are required.
The checkpoint path is specified in the evaluation script.

## Evaluation Metrics

- Per-image macro Dice
- Per-image macro IoU
- Normalized class-score confidence
- Predictive entropy
- SSIM
- PSNR
- Brightness
- Contrast
- Sharpness
- Pixel accuracy
- Confusion matrices

## Main Findings

### RQ1: Confidence Reliability

Pearson correlation between confidence and Dice: 0.5151.

Using Dice below 0.6 as an experimental failure threshold:

- Total failures: 1840
- Failures with confidence >= 0.9: 681
- Missed failure rate at this confidence threshold: 37.01%

Confidence alone does not reliably identify all segmentation
failures.

### RQ2: Image Quality and Segmentation

Pearson correlation between SSIM and Dice: 0.0676.
Spearman correlation: 0.0821.

Severe smoke:
- SSIM: 0.7352
- Dice: 0.6270

Severe blood:
- SSIM: 0.9036
- Dice: 0.5446

Higher structural image similarity does not necessarily
imply higher segmentation accuracy across degradation types.

### RQ3: Spatial Information

Pending spatial degradation analysis.

### RQ4: Perception Failure Detection

Pending development and case-separated validation of
a lightweight reliability estimator.

## Limitations

- Six independent test surgical cases.
- Artificially generated degradations.
- Confidence estimates are not calibrated probabilities.
- Failure thresholds are experimental, not clinically validated.
- Test per-image macro IoU differs from dataset-level mIoU.
- Pooled correlations may conceal condition-specific relationships.
- RQ3 and RQ4 have not yet been completed.

