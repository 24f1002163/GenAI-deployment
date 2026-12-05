import torch
from pathlib import Path

for name in ["c3", "e5"]:

    source = Path("weights") / f"{name}.pth"
    destination = Path("weights") / f"{name}_inference.pth"

    checkpoint = torch.load(
        source,
        map_location="cpu",
        weights_only=True
    )

    state_dict = checkpoint["model_state_dict"]

    torch.save(state_dict, destination)

    # Reload and verify the extracted weights
    extracted = torch.load(
        destination,
        map_location="cpu",
        weights_only=True
    )

    assert state_dict.keys() == extracted.keys()

    for key in state_dict:
        assert torch.equal(state_dict[key], extracted[key]), (
            f"Mismatch in {key}"
        )

    original_mb = source.stat().st_size / 1e6
    extracted_mb = destination.stat().st_size / 1e6

    print(f"\nModel: {name}")
    print(f"Original size: {original_mb:.2f} MB")
    print(f"Extracted size: {extracted_mb:.2f} MB")
    print(f"Reduction: {(1 - extracted_mb/original_mb)*100:.2f}%")
    print(f"Saved to: {destination}")
    print("All model tensors verified successfully")

print("\nBoth inference checkpoints are ready.")