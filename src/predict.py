import argparse
from pathlib import Path

import torch
from PIL import Image

from common import CLASSES, EXTENSIONS, ROOT, build_model, device, transform


@torch.inference_mode()
def predict(path, checkpoint):
    if checkpoint is None:
        # ISO dates sort chronologically, so the largest path selects the newest dated run.
        checkpoint = max((ROOT/"models").glob("resnet18_????-??-??/best.pth"), default=None)
        if checkpoint is None:
            raise SystemExit("No checkpoint found in models/. Specify a .pth file.")
    files = sorted(p for p in path.iterdir() if p.is_file() and
                   p.suffix.lower() in EXTENSIONS) if path.is_dir() else [path]
    if not files:
        raise SystemExit("No supported images found.")
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    # Check class order as well as architecture to avoid silently swapping the predictions.
    if data["architecture"] != "resnet18" or data["classes"] != CLASSES:
        raise SystemExit("Incompatible checkpoint")
    target = device()
    model = build_model()
    model.load_state_dict(data["model_state_dict"])
    model.to(target).eval()
    preprocess = transform(data["image_size"])
    print(f"Model: resnet18_{data['version']}")
    failed = False
    for file in files:
        try:
            with Image.open(file) as image:
                tensor = preprocess(image.convert("RGB"))
        except OSError as error:
            print(f"Cannot read {file}: {error}")
            failed = True
            continue
        # Add a batch dimension for one image, then apply softmax across the two class scores.
        probs = model(tensor.unsqueeze(0).to(target)).softmax(1)[0].tolist()
        print(f"\nImage: {file}\nPrediction: {CLASSES[probs.index(max(probs))]}")
        print(f"Confidence: {max(probs):.2%}")
        for name, probability in zip(CLASSES, probs):
            print(f"{name}: {probability:.2%}")
    # Finish processing readable files before reporting a failure to the calling script.
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("checkpoint", type=Path, nargs="?")
    args = parser.parse_args()
    predict(args.image, args.checkpoint)
