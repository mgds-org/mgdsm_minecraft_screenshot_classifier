import argparse
from inspect import signature
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
import torch

from common import CLASSES, build_model


@torch.inference_mode()
def export(checkpoint, output):
    if output.suffix.lower() != ".onnx" or output.resolve() == checkpoint.resolve():
        raise SystemExit("Choose a separate .onnx output file.")
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    data = data.get("model", data)
    if data.get("architecture") != "resnet18" or data.get("classes") != CLASSES:
        raise SystemExit("Incompatible checkpoint. Expected a project ResNet18 checkpoint.")

    model = build_model()
    model.load_state_dict(data["model_state_dict"])
    model.eval()
    size = data["image_size"]
    sample = torch.zeros(1, 3, size, size)
    # Use the same exporter on older and newer PyTorch versions.
    options = {"dynamo": False} if "dynamo" in signature(torch.onnx.export).parameters else {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        temporary = Path(directory) / "model.onnx"
        torch.onnx.export(
            model, sample, str(temporary), opset_version=17,
            input_names=["images"], output_names=["logits"],
            dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
            **options,
        )
        onnx.checker.check_model(str(temporary))
        temporary.replace(output)
    print(f"Saved {output} (images: [batch, 3, {size}, {size}], logits: [batch, 2])")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export a ResNet18 checkpoint to ONNX.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("-o", "--output", type=Path, help="Defaults to the checkpoint path with .onnx suffix")
    args = parser.parse_args()
    export(args.checkpoint, args.output or args.checkpoint.with_suffix(".onnx"))
