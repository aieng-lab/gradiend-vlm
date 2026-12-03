"""Fit a new native classifier head on a frozen pretrained vision backbone."""

from __future__ import annotations

import json
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from math import isfinite
from os import PathLike
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image, ImageOps

from .config import _class_names
from .data import VisionClassificationExample
from .model import _backbone_parameters, _label_names


CLASSIFICATION_HEAD_METADATA = "classification_head.json"


def _head_training_rows(rows, label_names):
    labels = set(label_names)
    train = []
    for row in rows:
        if not isinstance(row, VisionClassificationExample):
            raise TypeError("rows must contain validated VisionClassificationExample objects.")
        if row.split == "train" and row.label in labels:
            train.append(row)
    return train


def classification_head_training_fingerprint(rows, label_names):
    """Hash the ordered training images, labels, and contents using bounded reads."""
    fingerprint = sha256()
    for row in _head_training_rows(rows, label_names):
        path = row.image.expanduser().resolve(strict=True)
        content = sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                content.update(block)
        record = json.dumps([str(path), row.label, content.hexdigest()], separators=(",", ":"))
        fingerprint.update(record.encode("utf-8") + b"\n")
    return fingerprint.hexdigest()


def _initialize_classifier(base_model, revision, names):
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    source, loading = AutoModelForImageClassification.from_pretrained(
        base_model, revision=revision, torch_dtype=torch.float32, output_loading_info=True,
    )
    _backbone_parameters(source)
    backbone = source.base_model.state_dict()
    prefix = source.base_model_prefix
    backbone_keys = set(backbone) | {f"{prefix}.{name}" for name in backbone}
    missing = backbone_keys.intersection(loading["missing_keys"])
    if missing:
        raise ValueError(f"The pretrained vision backbone is missing weights: {sorted(missing)}.")

    config = deepcopy(source.config)
    config.num_labels = len(names)
    config.id2label = dict(enumerate(names))
    config.label2id = {name: index for index, name in config.id2label.items()}
    config.problem_type = "single_label_classification"
    model = AutoModelForImageClassification.from_config(config, torch_dtype=torch.float32)
    model.base_model.load_state_dict(backbone, strict=True)
    del source, backbone

    _label_names(model)
    resolved_revision = getattr(config, "_commit_hash", None) or revision
    processor = AutoImageProcessor.from_pretrained(base_model, revision=resolved_revision)
    return model, processor, resolved_revision


def train_classification_head(
    base_model,
    rows,
    output_path,
    *,
    label_names,
    revision=None,
    device=None,
    batch_size=16,
    num_train_epochs=5,
    learning_rate=1e-3,
    seed=0,
) -> str:
    """Train a fresh native head using only selected labels in the training split.

    ``rows`` must be validated :class:`VisionClassificationExample` rows. The
    order of ``label_names`` defines the exported class IDs. ``output_path``
    must be absent. The destination is published with the native classifier,
    its image processor, and training metadata after the fit succeeds.
    """
    if not isinstance(base_model, (str, PathLike)) or not str(base_model).strip():
        raise TypeError("base_model must be a non-empty Hugging Face ID or checkpoint path.")
    base_model = str(base_model)
    if not isinstance(output_path, (str, PathLike)) or not str(output_path).strip():
        raise TypeError("output_path must be a non-empty checkpoint path.")
    output = Path(output_path).expanduser()
    if output.resolve() == Path(base_model).expanduser().resolve():
        raise ValueError("Use a different output path to preserve the pretrained checkpoint.")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Checkpoint destination already exists: {output}.")
    if type(batch_size) is not int or batch_size < 1 or type(num_train_epochs) is not int or num_train_epochs < 1:
        raise ValueError("batch_size and num_train_epochs must be positive integers.")
    if isinstance(learning_rate, bool) or not isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive.")
    learning_rate = float(learning_rate)
    if type(seed) is not int or not 0 <= seed < 2 ** 64:
        raise ValueError("seed must be an unsigned 64-bit integer.")

    names = _class_names(label_names, "label_names")
    if len(names) < 2:
        raise ValueError("label_names must contain at least two classes.")
    label2id = {name: index for index, name in enumerate(names)}
    train = _head_training_rows(rows, names)
    counts = Counter(row.label for row in train)
    missing = label2id.keys() - counts.keys()
    if missing:
        raise ValueError(f"No training images for the selected labels: {sorted(missing)}.")
    fingerprint = classification_head_training_fingerprint(train, names)

    device = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng_devices = [device] if device.type == "cuda" else []
    shuffle = torch.Generator().manual_seed(seed)
    with torch.random.fork_rng(devices=rng_devices):
        torch.random.default_generator.manual_seed(seed)
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        model, processor, resolved_revision = _initialize_classifier(base_model, revision, names)
        model.to(device).train()
        model.base_model.eval()
        backbone_names = _backbone_parameters(model)
        model.requires_grad_(False)
        head = [
            parameter.requires_grad_(True)
            for name, parameter in model.named_parameters() if name not in backbone_names
        ]
        optimizer = torch.optim.Adam(head, lr=learning_rate)
        for _ in range(num_train_epochs):
            order = torch.randperm(len(train), generator=shuffle).tolist()
            epoch_loss = 0.0
            for start in range(0, len(order), batch_size):
                batch = [train[index] for index in order[start:start + batch_size]]
                images = []
                for row in batch:
                    with Image.open(row.image) as image:
                        images.append(ImageOps.exif_transpose(image).convert("RGB"))
                inputs = processor(images=images, return_tensors="pt").to(device)
                target = torch.tensor([label2id[row.label] for row in batch], device=device, dtype=torch.long)
                logits = model(**inputs, return_dict=True).logits.float()
                if logits.shape != (len(batch), len(names)):
                    raise ValueError(f"Expected native classifier logits of shape {(len(batch), len(names))}, got {tuple(logits.shape)}.")
                loss = torch.nn.functional.cross_entropy(logits, target)
                if not bool(loss.isfinite()):
                    raise ValueError("The fresh image-classification head produced a non-finite training loss.")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.detach().item() * len(batch)

    metadata = {
        "schema_version": 1, "base_model": base_model, "revision": revision, "resolved_revision": resolved_revision,
        "fit_split": "train", "labels": list(names), "label2id": label2id,
        "training_fingerprint": fingerprint,
        "train_images": len(train), "train_images_by_label": dict(counts),
        "seed": seed, "batch_size": batch_size, "num_train_epochs": num_train_epochs,
        "learning_rate": learning_rate, "last_epoch_mean_step_loss": epoch_loss / len(train),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}.", dir=output.parent) as temporary:
        staged = Path(temporary) / "checkpoint"
        model.eval().save_pretrained(staged)
        processor.save_pretrained(staged)
        (staged / CLASSIFICATION_HEAD_METADATA).write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Checkpoint destination already exists: {output}.")
        staged.rename(output)
    return str(output)
