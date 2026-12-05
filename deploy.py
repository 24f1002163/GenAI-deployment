from huggingface_hub import HfApi
from pathlib import Path

api = HfApi()

# Replace this with your actual Hugging Face Space ID
REPO_ID = "24f1002163/industrial-surface-defect-detection"

files = [
    "README.md",
    "app.py",
    "model.py",
    "inference.py",
    "requirements.txt",
    "weights/c3_inference.pth",
    "weights/e5_inference.pth"
]

# Verify all required files exist
for file in files:
    assert Path(file).is_file(), f"Missing file: {file}"
    print(f"Verified: {file}")

print("\nUploading deployment files...")

api.upload_folder(
    folder_path=".",
    repo_id=REPO_ID,
    repo_type="space",
    allow_patterns=files,
    commit_message="Deploy C3 and E5 segmentation ensemble"
)

print("\nUpload completed successfully.")
print(f"https://huggingface.co/spaces/{REPO_ID}")