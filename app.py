import os

# Import spaces before PyTorch on Hugging Face
ON_SPACE = bool(os.environ.get("SPACE_ID"))

if ON_SPACE:
    import spaces

import time
import gradio as gr
import numpy as np
import torch

from PIL import Image
from inference import load_model, predict_masks, CLASSES


# Device configuration
DEVICE = torch.device("cuda" if ON_SPACE else "cpu")


# Load both trained models once at startup
print("Loading C3 and E5 models...")

c3_model = load_model("c3").to(DEVICE)
e5_model = load_model("e5").to(DEVICE)

print("Both models loaded successfully")


# Defect colours
COLORS = [
    [255, 0, 0],
    [255, 255, 0],
    [0, 100, 255],
    [0, 255, 0]
]

COLOR_NAMES = ["Red", "Yellow", "Blue", "Green"]


# Run the ensemble
def run_inference(image_path):

    with Image.open(image_path) as image:
        return predict_masks(
            image,
            c3_model,
            e5_model,
            DEVICE
        )


# Request GPU only during inference on ZeroGPU
if ON_SPACE:
    run_inference = spaces.GPU(run_inference)


# Process uploaded image and display predictions
def detect_defects(image_path):

    if image_path is None:
        raise gr.Error("Please upload an image.")

    try:
        with Image.open(image_path) as image:
            if image.size != (800, 128):
                raise gr.Error(
                    "Image must be 800 pixels wide "
                    "and 128 pixels high."
                )

            original = np.asarray(
                image.convert("RGB"),
                dtype=np.float32
            )

    except OSError:
        raise gr.Error("Unable to read the uploaded image.")

    # Run inference
    start = time.perf_counter()

    masks = run_inference(image_path)

    elapsed = time.perf_counter() - start

    # Generate overlay and defect summary
    overlay = original.copy()
    summary = []
    mask_images = []

    for c, defect in enumerate(CLASSES):

        mask = masks[c].astype(bool)
        pixels = int(mask.sum())

        coverage = 100 * pixels / (128 * 800)

        overlay[mask] = (
            0.5 * overlay[mask]
            + 0.5 * np.array(COLORS[c])
        )

        summary.append([
            defect,
            COLOR_NAMES[c],
            "Detected" if pixels > 0 else "Not detected",
            pixels,
            round(coverage, 2)
        ])

        mask_images.append(
            Image.fromarray(masks[c] * 255)
        )

    overlay = Image.fromarray(
        overlay.astype(np.uint8)
    )

    detected = [
        CLASSES[c]
        for c in range(4)
        if masks[c].any()
    ]

    if detected:
        status = "Detected defects: " + ", ".join(detected)
    else:
        status = "No defects detected"

    status += f"\n\nProcessing time: {elapsed:.2f} seconds"

    return (
        Image.fromarray(original.astype(np.uint8)),
        overlay,
        summary,
        status,
        *mask_images
    )


# Gradio interface
with gr.Blocks(
    title="Industrial Surface Defect Detection"
) as demo:

    gr.Markdown(
        """
        # Industrial Surface Defect Detection

        Semantic segmentation using a
        ConvNeXt-Tiny + FPN 

        Upload an industrial surface image of
        **800 × 128 pixels** to detect and localise defects.
        """
    )

    image_input = gr.File(
        label="Upload industrial surface image",
        file_types=["image"],
        type="filepath"
    )

    predict_button = gr.Button(
        "Detect defects",
        variant="primary"
    )

    with gr.Row():

        original_output = gr.Image(
            label="Original image",
            interactive=False,
            format="png"
        )

        overlay_output = gr.Image(
            label="Segmentation overlay",
            interactive=False,
            format="png"
        )

    status_output = gr.Markdown()

    gr.Markdown("## Defect summary")

    summary_output = gr.Dataframe(
        headers=[
            "Defect",
            "Colour",
            "Status",
            "Predicted pixels",
            "Coverage (%)"
        ],
        datatype=[
            "str",
            "str",
            "str",
            "number",
            "number"
        ],
        interactive=False
    )

    gr.Markdown("## Individual segmentation masks")

    with gr.Row():

        mask_a = gr.Image(
            label="Defect A — Red",
            interactive=False,
            format="png"
        )

        mask_b = gr.Image(
            label="Defect B — Yellow",
            interactive=False,
            format="png"
        )

    with gr.Row():

        mask_c = gr.Image(
            label="Defect C — Blue",
            interactive=False,
            format="png"
        )

        mask_d = gr.Image(
            label="Defect D — Green",
            interactive=False,
            format="png"
        )

    # gr.Markdown(
    #     """
    #     ---
    #     ### Model information

    #     - Architecture: ConvNeXt-Tiny + FPN
    #     - Ensemble: C3 (70%) + E5 (30%)
    #     - Four-way test-time augmentation
    #     - Class-specific probability thresholds
    #     - Connected component filtering
    #     - Kaggle public leaderboard score: **0.71359**

    #     Research and educational demonstration.
    #     """
    # )

    predict_button.click(
        fn=detect_defects,
        inputs=image_input,
        outputs=[
            original_output,
            overlay_output,
            summary_output,
            status_output,
            mask_a,
            mask_b,
            mask_c,
            mask_d
        ],
        concurrency_limit=1
    )


if __name__ == "__main__":
    demo.queue().launch()