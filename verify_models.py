import torch
from model import ConvNeXtTinyFPN

for name in ["c3", "e5"]:

    print(f"\nVerifying {name}...")

    model = ConvNeXtTinyFPN(
        num_classes=4,
        fpn_channels=64
    )

    weights = torch.load(
        f"weights/{name}_inference.pth",
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(weights, strict=True)
    model.eval()

    print("Strict checkpoint loading passed")

    params = sum(p.numel() for p in model.parameters())

    print(f"Parameters: {params:,}")

    x = torch.randn(1, 3, 128, 800)

    with torch.inference_mode():
        logits = model(x)
        probs = torch.sigmoid(logits)

    assert logits.shape == (1, 4, 128, 800)
    assert torch.isfinite(probs).all()

    print("Input shape:", tuple(x.shape))
    print("Output shape:", tuple(logits.shape))
    print("Forward pass passed")

    del model, weights

print("\nBoth models verified successfully.")