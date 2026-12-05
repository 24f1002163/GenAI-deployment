import torch
from pathlib import Path

for name in ["c3", "e5"]:
    path = Path("weights") / f"{name}.pth"

    print(f"\nInspecting {name}")
    print("File size (MB):", round(path.stat().st_size / 1e6, 2))

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    print("Checkpoint type:", type(checkpoint).__name__)

    if isinstance(checkpoint, dict):
        for key, value in checkpoint.items():
            print(f"{key}: {type(value).__name__}")