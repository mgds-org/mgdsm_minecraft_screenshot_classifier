from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import models, transforms as T

# Each position is both a training label and an output index in saved models.
CLASSES = ["not_minecraft_screenshot", "minecraft_screenshot"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
ROOT = Path(__file__).resolve().parents[1]


def device(name="auto"):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(name)


def build_model(pretrained=False):
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    # Keep the ResNet feature extractor and give each class its own output logit.
    model.fc = torch.nn.Linear(model.fc.in_features, 2)
    return model


def transform(size, train=False):
    ops = [T.Resize((size, size))]
    # Only augment training images so validation and prediction use the same fixed input pipeline.
    if train:
        ops += [T.RandomHorizontalFlip(), T.ColorJitter(0.2, 0.2, 0.15)]
    # Use the ImageNet channel statistics expected by the pretrained weights.
    return T.Compose(ops + [T.ToTensor(), T.Normalize(
        [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def read_image(source, index):
    if isinstance(source, list):
        with Image.open(source[index]) as im:
            return im.convert("RGB")
    return source[index]["image"].convert("RGB")


class Screenshots(Dataset):
    def __init__(self, sources, rows, preprocessing):
        self.sources, self.rows, self.preprocessing = sources, rows, preprocessing

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        # Resolve each row on demand so the dataset can mix file paths and Hugging Face rows
        # without keeping all decoded images in memory.
        key, index, label = self.rows[i]
        return self.preprocessing(read_image(self.sources[key], index)), label


def select(source, spec, rng):
    indices = list(range(len(source)))
    if "include_labels" in spec or "exclude_labels" in spec:
        # Match labels by name because numeric IDs can differ between datasets.
        names = source.features["label"].names
        include = set(spec.get("include_labels", names))
        exclude = set(spec.get("exclude_labels", []))
        if (include | exclude) - set(names):
            raise ValueError(f"Unknown label in {spec}, available: {names}")
        indices = [i for i, value in enumerate(source["label"])
                   if names[value] in include - exclude]
    count = spec.get("samples", "all")
    if not indices or (count != "all" and
                       (type(count) is not int or not 0 < count <= len(indices))):
        raise ValueError(f"{spec['id']}: requested {count}, available {len(indices)}")
    return indices if count == "all" else sorted(rng.sample(indices, count))


def partition(source, indices, ratio, rng):
    n = len(indices)
    if n < 2:
        return indices, []
    # Reserve at least one image for each split when the source has enough samples.
    target = max(1, min(n - 1, round(n * ratio)))
    if "session_id" in getattr(source, "column_names", []):
        groups = defaultdict(list)
        sessions = list(source["session_id"])
        for i in indices:
            groups[sessions[i]].append(i)
        if len(groups) > 1:
            # Keep each session together so similar frames cannot leak across splits.
            # Choose the shuffled prefix closest to the target, leaving one session for training.
            blocks = list(groups.values())
            rng.shuffle(blocks)
            sizes = []
            total = 0
            for block in blocks[:-1]:
                total += len(block)
                sizes.append(abs(total - target))
            cut = sizes.index(min(sizes)) + 1
            return ([i for b in blocks[cut:] for i in b],
                    [i for b in blocks[:cut] for i in b])
        # With only one session, hold out the last numbered frames as a contiguous block.
        names = list(source["file_name"])
        indices.sort(key=lambda i: int(Path(names[i]).stem))
    else:
        rng.shuffle(indices)
    return indices[:-target], indices[-target:]


