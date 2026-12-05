import time
import torch
import numpy as np
from pathlib import Path
from PIL import Image

from inference import load_model, predict_masks, CLASSES

# Use CPU for the initial local test
device = torch.device("cpu")

# Load both models
print("Loading C3 and E5 models...")

c3_model = load_model("c3")
e5_model = load_model("e5")

# Load original image
image = Image.open("test_images/01FR6RG5CM.jpg")

print("Image size:", image.size)

# Run ensemble inference
start = time.perf_counter()

masks = predict_masks(
    image, c3_model, e5_model, device
)

elapsed = time.perf_counter() - start

assert masks.shape == (4, 128, 800)
assert np.isin(masks, [0, 1]).all()

print("Inference time:", round(elapsed, 2), "seconds")
print("Mask shape:", masks.shape)

# Create coloured overlay
original = np.asarray(
    image.convert("RGB"), dtype=np.float32
)

overlay = original.copy()

colors = [
    [255, 0, 0],
    [255, 255, 0],
    [0, 100, 255],
    [0, 255, 0]
]

for c, defect in enumerate(CLASSES):

    mask = masks[c].astype(bool)
    pixels = int(mask.sum())

    print(f"{defect}: {pixels} predicted pixels")

    overlay[mask] = (
        0.5 * overlay[mask]
        + 0.5 * np.array(colors[c])
    )

# Save predictions
output_dir = Path("test_outputs")
output_dir.mkdir(exist_ok=True)

Image.fromarray(
    overlay.astype(np.uint8)
).save(output_dir / "prediction.png")

for c, defect in enumerate(CLASSES):
    Image.fromarray(
        masks[c] * 255
    ).save(output_dir / f"{defect}.png")

np.save(output_dir / "masks.npy", masks)

print("Predictions saved to test_outputs/")
print("Inference test passed")