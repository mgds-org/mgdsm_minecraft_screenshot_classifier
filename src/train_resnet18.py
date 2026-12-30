import argparse
import json
import logging
import random
import time
from datetime import date
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from common import CLASSES, ROOT, Screenshots, build_model, device, transform
from preparation import prepare


def run_epoch(model, loader, criterion, target, optimizer=None):
    training = optimizer is not None
    # Keep frozen BatchNorm statistics fixed. Enable training mode only for layers being updated.
    model.eval()
    if training:
        model.fc.train()
        if next(model.layer4.parameters()).requires_grad:
            model.layer4.train()
    cm = torch.zeros(2, 2, dtype=torch.long)
    total = denominator = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(target), labels.to(target)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            # Undo the weighted batch mean so each sample contributes its class weight to the epoch loss.
            weight = criterion.weight[labels].sum().item()
            total += loss.item() * weight
            denominator += weight
            # Encode each pair as a bin from 0 to 3. Rows are true labels and columns are predictions.
            cm += torch.bincount((labels * 2 + logits.argmax(1)).cpu(),
                                 minlength=4).reshape(2, 2)
    tp = cm.diag()
    precision = tp / cm.sum(0).clamp_min(1)
    recall = tp / cm.sum(1).clamp_min(1)
    f1 = 2 * tp / (cm.sum(0) + cm.sum(1)).clamp_min(1)
    return dict(loss=total / denominator, accuracy=(tp.sum()/cm.sum()).item(),
                precision=precision.tolist(), recall=recall.tolist(), f1=f1.tolist(),
                macro_f1=f1.mean().item(), confusion_matrix=cm.tolist())


def validate(config):
    version = str(config["model"]["version"])
    if date.fromisoformat(version).isoformat() != version:
        raise ValueError("Expected YYYY-MM-DD")
    t = config["training"]
    if not 0 < t["validation_ratio"] < 1 or t["num_workers"] < 0:
        raise ValueError("Invalid validation_ratio or num_workers")
    if min(t["batch_size"], t["image_size"], t["early_stopping"]["patience"]) < 1:
        raise ValueError("Expected positive batch_size, image_size and patience")
    for phase in ("head", "fine_tune"):
        if t[phase]["epochs"] < 1 or t[phase]["lr"] <= 0:
            raise ValueError(f"Invalid epochs or lr for {phase}")
    for group in ("positive", "negative"):
        if not config["datasets"][group]:
            raise ValueError(f"Missing {group} datasets")
        for spec in config["datasets"][group]:
            if not spec["id"] or spec.get("format", "parquet") not in ("parquet", "image_folder"):
                raise ValueError(f"Invalid dataset: {spec}")
    return version


def save_checkpoint(data, path):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def train(path, resume=False):
    raw = path.read_text(encoding="utf-8")
    config = yaml.safe_load(raw)
    version = validate(config)
    t = config["training"]
    target = device(t["device"])
    random.seed(t["seed"])
    torch.manual_seed(t["seed"])
    out = ROOT / config["model"]["output_dir"] / f"resnet18_{version}"
    best_path = out / "best.pth"
    last_path = out / "last.pth"
    metrics_path = out / "metrics.json"
    state = None
    history = []
    if resume:
        # Prefer the full training state. Older runs may only have the best model weights.
        source = last_path if last_path.exists() else best_path
        state = torch.load(source, map_location="cpu", weights_only=True)
        previous = state["config"] if source == last_path else yaml.safe_load(
            (out / "config.yaml").read_text(encoding="utf-8"))
        if previous != config or state.get("model", state)["classes"] != CLASSES:
            raise ValueError("Resume requires the original configuration and classes")
        if source == last_path:
            history = state["history"]
            # Repair best.pth if the run stopped between the two checkpoint writes.
            if state["improved"]:
                save_checkpoint(state["model"], best_path)
            elif not best_path.exists():
                raise FileNotFoundError(best_path)
        else:
            records = json.loads(metrics_path.read_text())
            # Discard later epochs from the active history because their weights were lost.
            history = records[:records.index(state["metrics"]) + 1]
            if len(history) < len(records):
                (out / "metrics.before-resume.json").write_text(json.dumps(records, indent=2))
    elif best_path.exists() or last_path.exists():
        raise FileExistsError(f"{out} contains checkpoints. Use --resume or change version/output_dir.")
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out/"training.log")])
    logging.info("ResNet18 %s on %s, classes %s", version, target, CLASSES)
    (out/"config.yaml").write_text(raw, encoding="utf-8")
    sources, train_rows, val_rows, stats = prepare(config)
    (out/"dataset_stats.json").write_text(json.dumps(stats, indent=2))
    counts = torch.bincount(torch.tensor([r[2] for r in train_rows])).float()
    logging.info("Train counts %s, validation counts %s", counts.tolist(),
                 torch.bincount(torch.tensor([r[2] for r in val_rows])).tolist())
    # Inverse frequency gives both classes equal total weight across the training set.
    weights = counts.sum() / (2 * counts) if t["class_weights"] else torch.ones(2)
    criterion = torch.nn.CrossEntropyLoss(weight=weights.to(target))

    def loader(rows, training):
        ds = Screenshots(sources, rows, transform(t["image_size"], training))
        return DataLoader(ds, batch_size=t["batch_size"], shuffle=training,
                          num_workers=t["num_workers"], pin_memory=target.type == "cuda")

    training = loader(train_rows, True)
    validation = loader(val_rows, False)
    if not resume and config.get("download", {}).get("offline"):
        from torchvision.models import ResNet18_Weights
        weights = Path(torch.hub.get_dir()) / "checkpoints" / Path(ResNet18_Weights.DEFAULT.url).name
        if not weights.is_file():
            raise FileNotFoundError(f"Offline: missing {weights}")
    model = build_model(pretrained=not resume).to(target)
    # Train the new classifier first while preserving the pretrained features.
    model.requires_grad_(False)
    model.fc.requires_grad_(True)
    best = min((r["validation"]["loss"] for r in history), default=float("inf"))
    if resume:
        model.load_state_dict(state.get("model", state)["model_state_dict"])
        logging.info("Resuming after %s epoch %d from %s", history[-1]["phase"],
                     history[-1]["epoch"], source)
        if source == best_path:
            logging.warning("Legacy checkpoint: restarting Adam from best weights")
        metrics_path.write_text(json.dumps(history, indent=2))
    for phase in ("head", "fine_tune"):
        if state and phase != history[-1]["phase"]:
            continue
        if phase == "fine_tune":
            if not t[phase]["enabled"]:
                break
            # Start fine-tuning from the best head checkpoint unless resuming this phase.
            if not state:
                checkpoint = torch.load(best_path, map_location="cpu", weights_only=True)
                model.load_state_dict(checkpoint["model_state_dict"])
            model.layer4.requires_grad_(True)
        optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),
                                     lr=t[phase]["lr"], weight_decay=t["weight_decay"])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **t["scheduler"])
        stale, phase_best = 0, float("inf")
        first = 1
        if state:
            first = history[-1]["epoch"] + 1
            if "optimizer" in state:
                optimizer.load_state_dict(state["optimizer"])
                scheduler.load_state_dict(state["scheduler"])
                stale, phase_best = state["stale"], state["phase_best"]
                # Restore random streams after model initialization so it cannot shift the next shuffle.
                random.setstate(state["python_rng"])
                torch.set_rng_state(state["torch_rng"])
                if target.type == "cuda" and state["cuda_rng"] is not None:
                    torch.cuda.set_rng_state(state["cuda_rng"], target)
            else:
                for record in history:
                    if record["phase"] == phase:
                        scheduler.step(record["validation"]["loss"])
                phase_best = best
            state = None
        for epoch in range(first, t[phase]["epochs"] + 1):
            if stale >= t["early_stopping"]["patience"]:
                break
            start = time.monotonic()
            tr = run_epoch(model, training, criterion, target, optimizer)
            val = run_epoch(model, validation, criterion, target)
            record = dict(phase=phase, epoch=epoch, lr=optimizer.param_groups[0]["lr"],
                          seconds=round(time.monotonic()-start, 2), train=tr, validation=val)
            history.append(record)
            logging.info("%s", json.dumps(record, allow_nan=False))
            loss = val["loss"]
            # Choose the best model across both phases, but count early stopping patience within each phase.
            improved = loss < best
            best = min(loss, best)
            scheduler.step(loss)
            if loss < phase_best:
                phase_best, stale = loss, 0
            else:
                stale += 1
            checkpoint = dict(architecture="resnet18", version=version, classes=CLASSES,
                              image_size=t["image_size"], metrics=record,
                              model_state_dict=model.state_dict())
            # Save the full state every epoch so resuming also restores Adam and the learning rate schedule.
            save_checkpoint(dict(
                config=config, model=checkpoint, history=history, improved=improved,
                optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                stale=stale, phase_best=phase_best, python_rng=random.getstate(),
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(target) if target.type == "cuda" else None,
            ), last_path)
            if improved:
                save_checkpoint(checkpoint, best_path)
                logging.info("Saved %s", best_path)
            metrics_path.write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--resume", action="store_true", help="Continue from last.pth or legacy best.pth")
    args = parser.parse_args()
    train(args.config, args.resume)
