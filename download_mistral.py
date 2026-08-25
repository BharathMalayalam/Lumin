import sys
import time
from pathlib import Path
from huggingface_hub import snapshot_download

import os

def download_model():
    print("Preparing download for Mistral-7B-Instruct-v0.3...")
    env_dir = os.getenv('MISTRAL_MODEL_DIR')
    if env_dir:
        mistral_models_path = Path(env_dir)
    else:
        mistral_models_path = Path(__file__).parent.resolve().joinpath('mistral_models', '7B-Instruct-v0.3')
    mistral_models_path.mkdir(parents=True, exist_ok=True)
    print(f"Target Directory: {mistral_models_path}")

    max_retries = 10
    for attempt in range(1, max_retries + 1):
        try:
            print(f"Download attempt {attempt}/{max_retries}...")
            snapshot_download(
                repo_id="mistralai/Mistral-7B-Instruct-v0.3",
                allow_patterns=["params.json", "consolidated.safetensors", "tokenizer.model.v3"],
                local_dir=mistral_models_path,
                max_workers=2
            )
            print("Download completed successfully!")
            break
        except Exception as e:
            print(f"Attempt {attempt} failed with error: {e}")
            if attempt < max_retries:
                print("Retrying in 5 seconds...")
                time.sleep(5)
            else:
                print("All retries exhausted.")
                raise

if __name__ == "__main__":
    download_model()
