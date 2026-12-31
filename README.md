# Minecraft Screenshot Classifier

This binary classifier uses ResNet18 to identify screenshots of Minecraft gameplay.

## Installation and setup

With Python 3.10 or later, run these commands from the project root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/train_resnet18.py configs/resnet18.yaml
```

The first run downloads pretrained ImageNet weights and datasets from Hugging Face.
Allow several gigabytes of free disk space for the caches. Set `download.cache_dir` and
`TORCH_HOME` to change the cache locations. If you hit Hugging Face rate limits,
you can set `HF_TOKEN`.

With the device set to `auto`, training uses CUDA if available, then MPS,
and falls back to the CPU.

## Data

The YAML configuration maps `positive` to class 1 (Minecraft gameplay frames)
and `negative` to class 0 (other games, user interfaces, memes, and skins).
The default configuration uses all matching images from five sources.

- [Minecraft Gameplay Frames](https://huggingface.co/datasets/mgds-org/minecraft-gameplay-frames)
- [Gameplay Images](https://huggingface.co/datasets/Bingsu/Gameplay_Images) uses `include_labels` and `exclude_labels` to filter by the `Minecraft` label.
- [ScreenSpot-Pro](https://huggingface.co/datasets/Voxel51/ScreenSpot-Pro) uses the `image_folder` format.
- [Minecraft Memes](https://huggingface.co/datasets/mgds-org/minecraft-memes-negatives)
- [Minecraft Skins](https://huggingface.co/datasets/mgds-org/minecraft-skins-negatives)

When adding a source, choose one of two formats.

- **Parquet** — Store files under `data/<split>*.parquet` with an `image` field of type `Image` and an optional `label` field of type `ClassLabel`.
- **Image folder** — Set `format: image_folder` and specify the folder in `directory`.

Set `samples: all` or specify an integer such as `samples: 500`. The loader
samples without replacement and applies the limit separately to each entry
after filtering. It downloads entire Parquet files even for small sample sizes.
For a quick test, use four samples per entry and one epoch per training stage.

The loader counts identical RGB images only once and stops if their labels
conflict. It splits each entry into 80% training data and 20% validation data
using the `seed` from the YAML configuration. It groups Minecraft frames by
`session_id`. If there is only one session, it reserves the last frames in
numerical filename order for validation.

The Bingsu dataset lacks video IDs, so similar frames may appear in both
sets. Use new gameplay sessions for an independent evaluation.

## Training

The first stage trains only `fc`. The second stage starts from the best
weights from the first stage and fine-tunes both `fc` and `layer4`.
Set `fine_tune.enabled: false` to skip the second stage.

The training pipeline computes class weights from the training set.
It converts images to RGB, resizes them to 224 × 224 pixels, and applies
ImageNet normalization. Only training images receive random horizontal
flips and adjustments to brightness, contrast, and saturation.

Set `model.version` to a date in `YYYY-MM-DD` format. The training script
saves the checkpoint with the lowest validation loss as `best.pth` in
`models/resnet18_<date>/`, alongside `config.yaml`, `dataset_stats.json`,
`training.log`, and `metrics.json`. To continue with the same configuration, run

```bash
python src/train_resnet18.py configs/resnet18.yaml --resume
```

`last.pth` stores training state after each completed epoch. An interrupted epoch
starts over. Older runs resume from `best.pth` with a fresh Adam optimizer.
Any later metrics are backed up in `metrics.before-resume.json`. For a new run,
change the date or `output_dir`.

Metrics list `not_minecraft_screenshot` first and `minecraft_screenshot` second.
In the confusion matrix, rows represent true classes and columns represent
predicted classes.

## Prediction

```bash
python src/predict.py image.png
python src/predict.py image.png models/resnet18_2026-12-28/best.pth
python src/predict.py ./images/
```

By default, the prediction script selects the model with the latest date in
`models/`. If you used a different `output_dir`, pass the checkpoint path
explicitly. When given a directory, the script skips subdirectories.
For each file, it prints the predicted class and the softmax probabilities
for both classes.

## ONNX export

After installing the requirements, run

```bash
python src/export_onnx.py models/resnet18_2026-12-28/best.pth
```

The script writes `best.onnx` beside the checkpoint. Use `-o path/model.onnx` to choose another path.
Feed `images` a float32 batch shaped `[N, 3, image_size, image_size]` using the same
RGB preprocessing as `predict.py`. Apply softmax across axis 1 of `logits` to get
probabilities for `not_minecraft_screenshot` and `minecraft_screenshot`, in that order.

## Download and preprocessing settings

Configure these options in `configs/resnet18.yaml`.

| Option | Default | Purpose |
|---|---|---|
| download.cache_dir | /srv/storage/hf/.cache | Hugging Face home on this machine. Change it or omit it to use the environment default on another machine. |
| download.dataset_workers | 3 | Concurrent dataset tasks |
| download.file_workers | 16 | Shared download pool for images and Parquet shards |
| download.high_performance | true | Enable HF_XET_HIGH_PERFORMANCE for Xet transfers |
| download.max_retries | 3 | Additional attempts for transient download errors |
| download.offline | false | Use the last local dataset indexes and cached files |
| preprocessing.cache_enabled | true | Reuse image hashes and train/validation splits |
| preprocessing.num_workers | 4 | Parallel image decoding and hashing |

Run online once before enabling offline mode. Progress bars count files during
downloads and images during duplicate checks. Online runs check repository
revisions before reusing splits. The split cache depends on revisions, dataset
settings, seed and validation ratio. Changing sample counts reuses hashes for
previously processed images in the same revision. Disabling the preprocessing
cache recomputes hashes and splits without deleting HF files.

Indexes, hashes and split manifests live under `minecraft-screenshot-classifier`
inside the HF home directory. Offline runs require cached indexes, selected files
and ImageNet weights. Increasing sample counts may require additional downloads.
Use a new model version or output directory when repeating a completed run.
The separate `training.num_workers` option controls the training data loader.

## GPU throughput

```bash
.venv/bin/python src/benchmark_gpu.py
.venv/bin/python src/benchmark_gpu.py models/resnet18_2026-12-28/best.pth --batches 1 16 64 128 --fp16
```

The default run uses the latest dated checkpoint, FP32 and batch sizes
1, 2, 4, …, 512. Each size gets a warm-up before timed inference.
FPS counts frames across all batches. The third column shows mean time per
batch. Peak VRAM (MiB) is the maximum CUDA memory allocated by PyTorch
during timed inference for each batch size, including weights and inputs.
It excludes unused cache, CUDA context overhead and other processes.
The best result applies only to the tested sizes. Batches that run
out of CUDA memory are skipped.

The benchmark reuses random RGB tensors at the checkpoint resolution on
the GPU. It includes the model and softmax, excluding file access, decoding,
preprocessing and transfers between CPU and GPU.

## CPU throughput

```bash
.venv/bin/python src/benchmark_cpu.py
.venv/bin/python src/benchmark_cpu.py --threads 4 --batches 1 4 8
```

Pass a checkpoint path as the first argument or let the script select the
latest dated run with either `best.pth` or a file named after the run.
By default it uses PyTorch's CPU thread count and batches of 1, 2, 4, 8,
16 and 32. After five warm-up batches per size, it reports FPS and mean
milliseconds per batch for FP32 inference including softmax. Random input
tensors are reused, so image loading and preprocessing are excluded.
