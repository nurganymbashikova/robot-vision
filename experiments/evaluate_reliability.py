import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from PIL import Image
from scipy.ndimage import laplace
from skimage.metrics import structural_similarity
from torch.nn import functional as F
from torchvision import tv_tensors

ROOT = Path.cwd()
sys.path.insert(
    0, str(ROOT / "SurgeNetDINO-main/segmentation_finetuning")
)

from inference_utils import build_model

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=None)
parser.add_argument("--output", default="results/reliability")
args = parser.parse_args()

RUN = ROOT / "results/baseline_aws/2026-12-06_09-52-47"
CKPT = RUN / "best-epoch09.ckpt"

with open(RUN / "config.yaml") as f:
    config = yaml.safe_load(f)

device = torch.device("cuda")

data = SimpleNamespace(
    img_size=tuple(config["data"]["init_args"]["img_size"]),
    num_classes=config["data"]["init_args"]["num_classes"]
)

N = data.num_classes

with open(ROOT / "data/sisve/splits/test.csv") as f:
    samples = list(csv.DictReader(f))

# Check case-level separation as well as image separation.
test_cases = {s["case_id"] for s in samples}

for split in ["train", "val"]:
    with open(ROOT / f"data/sisve/splits/{split}.csv") as f:
        cases = {s["case_id"] for s in csv.DictReader(f)}
    print(f"{split}/test case overlap: {len(cases & test_cases)}")

if args.limit is not None:
    samples = samples[:args.limit]

conditions = [("clean", None)]

for kind in ["smoke", "blood"]:
    for level in ["L1_mild", "L2_moderate", "L3_severe"]:
        conditions.append((
            f"{kind}_{level}",
            ROOT / "data/sisve/processed" / kind / level
        ))

output = ROOT / args.output
output.mkdir(parents=True, exist_ok=True)

print("Loading trained checkpoint...", flush=True)
model = build_model(config, data, str(CKPT), device)
model.eval()

print("Model loaded.", flush=True)


@torch.no_grad()
def infer(rgb):
    frame = tv_tensors.Image(
        Image.fromarray(rgb)
    ).to(device)

    sizes = [frame.shape[-2:]]

    crops, origins = model.window_imgs_semantic([frame])

    with torch.autocast(
        device_type="cuda", dtype=torch.float16
    ):
        mask_logits, class_logits = model(crops)

    masks = F.interpolate(
        mask_logits[-1],
        data.img_size,
        mode="bilinear"
    )

    crop_scores = model.to_per_pixel_logits_semantic(
        masks, class_logits[-1]
    )

    scores = model.revert_window_logits_semantic(
        crop_scores, origins, sizes
    )[0].float()

    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite model scores")

    if scores.min().item() < -1e-6:
        raise ValueError("Unexpected negative class scores")

    prediction = scores.argmax(dim=0)

    scores = scores.clamp_min(0)
    total = scores.sum(dim=0, keepdim=True)

    probs = torch.where(
        total > 1e-8,
        scores / total.clamp_min(1e-8),
        torch.full_like(scores, 1.0 / N)
    )

    confidence = probs.max(dim=0).values

    entropy = -(
        probs * probs.clamp_min(1e-8).log()
    ).sum(dim=0)

    return (
        prediction.cpu().numpy(),
        confidence.cpu().numpy(),
        entropy.cpu().numpy()
    )


def segmentation_metrics(pred, gt):
    valid = (gt >= 0) & (gt < N)

    p = pred[valid].astype(np.int64)
    g = gt[valid].astype(np.int64)

    cm = np.bincount(
        N * g + p, minlength=N * N
    ).reshape(N, N)

    tp = np.diag(cm)
    gt_count = cm.sum(axis=1)
    pred_count = cm.sum(axis=0)

    denominator = gt_count + pred_count
    union = denominator - tp

    present = union > 0

    dice = 2 * tp[present] / denominator[present]
    iou = tp[present] / union[present]

    return (
        float(dice.mean()),
        float(iou.mean()),
        cm,
        valid
    )


def image_features(clean, rgb):
    x = rgb.astype(np.float32)
    gray = (
        0.299 * x[..., 0]
        + 0.587 * x[..., 1]
        + 0.114 * x[..., 2]
    )

    mse = np.mean(
        (clean.astype(np.float32) - x) ** 2
    )

    psnr = (
        10 * np.log10(255**2 / mse)
        if mse > 0 else float("inf")
    )

    ssim = structural_similarity(
        clean, rgb,
        channel_axis=-1,
        data_range=255
    )

    return {
        "ssim": float(ssim),
        "psnr": float(psnr),
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "sharpness": float(laplace(gray).var())
    }


total_images = len(samples) * len(conditions)
count = 0
writer = None

with open(output / "per_image_metrics.csv", "w", newline="") as f:

    for sample in samples:
        image_path = ROOT / sample["image"]
        mask_path = ROOT / sample["mask"]
        image_id = image_path.stem

        clean = np.array(
            Image.open(image_path).convert("RGB")
        )

        gt_image = Image.open(mask_path)

        if gt_image.size != (clean.shape[1], clean.shape[0]):
            gt_image = gt_image.resize(
                (clean.shape[1], clean.shape[0]),
                Image.Resampling.NEAREST
            )

        gt = np.array(gt_image)

        if gt.ndim != 2:
            raise ValueError(
                f"Unexpected mask shape: {mask_path}"
            )

        for condition, folder in conditions:

            if folder is None:
                rgb = clean
            else:
                rgb = np.array(
                    Image.open(
                        folder / f"{image_id}.png"
                    ).convert("RGB")
                )

            if rgb.shape != clean.shape:
                raise ValueError(
                    f"Image size mismatch: {image_id}"
                )

            pred, conf, entropy = infer(rgb)

            dice, miou, cm, valid = segmentation_metrics(
                pred, gt
            )

            row = {
                "image_id": image_id,
                "case_id": sample["case_id"],
                "condition": condition,
                "dice": dice,
                "miou": miou,
                "confidence": float(conf[valid].mean()),
                "confidence_std": float(conf[valid].std()),
                "confidence_p10": float(
                    np.percentile(conf[valid], 10)
                ),
                "entropy": float(entropy[valid].mean()),
                "entropy_std": float(entropy[valid].std()),
                "pixel_accuracy": float(
                    (pred[valid] == gt[valid]).mean()
                ),
                "confusion_matrix": json.dumps(cm.tolist()),
                **image_features(clean, rgb)
            }

            if writer is None:
                writer = csv.DictWriter(
                    f, fieldnames=list(row.keys())
                )
                writer.writeheader()

            writer.writerow(row)
            f.flush()

            pred_dir = output / "predictions" / condition
            pred_dir.mkdir(parents=True, exist_ok=True)

            Image.fromarray(
                pred.astype(np.uint8)
            ).save(pred_dir / f"{image_id}.png")

            count += 1

            print(
                f"[{count}/{total_images}] "
                f"{condition} | "
                f"Dice={dice:.4f} | "
                f"mIoU={miou:.4f} | "
                f"Confidence={row['confidence']:.4f}",
                flush=True
            )

print("Evaluation completed.")
print("Results:", output)
