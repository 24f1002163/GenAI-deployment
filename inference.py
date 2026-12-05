from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from model import ConvNeXtTinyFPN


# Inference configuration
H, W = 128, 800

CLASSES = [
    "defect_a",
    "defect_b",
    "defect_c",
    "defect_d"
]

THRESHOLDS = [0.160, 0.155, 0.180, 0.160]
MIN_AREAS = [60, 80, 80, 75]

MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
).reshape(3, 1, 1)

STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
).reshape(3, 1, 1)

WEIGHTS_DIR = Path(__file__).parent / "weights"


# Load trained model
def load_model(name):

    model = ConvNeXtTinyFPN()

    weights = torch.load(
        WEIGHTS_DIR / f"{name}_inference.pth",
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(weights, strict=True)
    model.eval()

    return model


# Image preprocessing
def preprocess(image):

    gray = np.asarray(
        image.convert("L"),
        dtype=np.float32
    )

    if gray.shape != (H, W):
        raise ValueError(
            "Input image must be 800 pixels wide "
            "and 128 pixels high."
        )

    x = (
        np.repeat((gray / 255.0)[None], 3, axis=0)
        - MEAN
    ) / STD

    return torch.from_numpy(x.copy()).unsqueeze(0)


# Four-way test-time augmentation
@torch.inference_mode()
def four_way_tta(model, x):

    pred = torch.zeros(
        (x.shape[0], 4, H, W),
        device=x.device,
        dtype=torch.float32
    )

    with torch.amp.autocast(
        device_type=x.device.type,
        dtype=torch.float16,
        enabled=x.device.type == "cuda"
    ):

        for dims in ((), (3,), (2,), (2, 3)):

            z = torch.flip(x, dims=dims) if dims else x

            logits = model(z)

            if dims:
                logits = torch.flip(logits, dims=dims)

            pred += torch.sigmoid(logits.float()) * 0.25

    return pred.cpu().numpy()


# Thresholding and connected component filtering
def postprocess_one(prob):

    result = np.zeros((4, H, W), dtype=np.uint8)

    for c in range(4):

        bw = (
            prob[c] >= THRESHOLDS[c]
        ).astype(np.uint8)

        n, labels, stats, _ = (
            cv2.connectedComponentsWithStats(
                bw,
                connectivity=8
            )
        )

        keep = np.flatnonzero(
            stats[:, cv2.CC_STAT_AREA] >= MIN_AREAS[c]
        )

        keep = keep[keep != 0]

        if len(keep):
            result[c] = np.isin(
                labels, keep
            ).astype(np.uint8)

    return result


# Complete ensemble inference
@torch.inference_mode()
def predict_masks(image, c3_model, e5_model, device):

    x = preprocess(image).to(device)

    c3_model = c3_model.to(device)
    e5_model = e5_model.to(device)

    c3_probs = four_way_tta(c3_model, x)[0]
    e5_probs = four_way_tta(e5_model, x)[0]

    # Preserve original C3 cache precision
    c3_probs = c3_probs.astype(
        np.float16
    ).astype(np.float32)

    # Original ensemble weights
    blended = 0.70 * c3_probs + 0.30 * e5_probs

    assert np.isfinite(blended).all()

    masks = postprocess_one(blended)

    return masks