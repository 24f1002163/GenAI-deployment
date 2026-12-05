import wandb
import hashlib
import shutil
from pathlib import Path

api = wandb.Api()

root = "24f1002163-dl-genai-project/24f1002163-t32026"

weights_dir = Path("weights")
weights_dir.mkdir(exist_ok=True)

models = [
    {
        "name": "C3",
        "artifact": "run-c-tiny-sharpness-best-model:v0",
        "filename": "best_model.pth",
        "destination": "c3.pth",
        "sha256": "54e27da6e7f0769e8687d1f8a696acaf014a904c598ffd06e2de49bbac6911ac"
    },
    {
        "name": "E5",
        "artifact": "e5-continue-epochs7to12-positive_ce:latest",
        "filename": "best.pth",
        "destination": "e5.pth",
        "sha256": "42183440bd45f1c7a7207161e08a753e4a914d0c2a334e218c852d3f42ba1283"
    }
]

for model in models:
    print(f"\nDownloading {model['name']}...")

    artifact = api.artifact(f"{root}/{model['artifact']}")
    folder = Path(artifact.download())

    matches = list(folder.rglob(model["filename"]))
    assert len(matches) == 1, "Checkpoint not uniquely identified"

    checkpoint = matches[0]

    h = hashlib.sha256()
    with checkpoint.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    actual_sha = h.hexdigest()

    assert actual_sha == model["sha256"], (
        f"{model['name']} checkpoint verification failed"
    )

    destination = weights_dir / model["destination"]
    shutil.copy2(checkpoint, destination)

    print("Artifact:", artifact.name)
    print("Version:", artifact.version)
    print("SHA-256:", actual_sha)
    print("Saved to:", destination.resolve())
    print("Size (MB):", round(destination.stat().st_size / 1e6, 2))
    print("Checkpoint verification passed")

print("\nBoth checkpoints successfully verified.")