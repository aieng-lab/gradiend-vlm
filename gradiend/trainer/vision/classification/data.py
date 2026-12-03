"""Image-classification manifests and optional matched-photo pairs."""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from numbers import Integral, Real
from os import PathLike
from pathlib import Path

import pandas as pd

from gradiend.util import normalize_split_name


_REQUIRED_FIELDS = ("image", "label", "split")
_SPLITS = {"train", "validation", "test"}


@dataclass(frozen=True)
class VisionClassificationExample:
    image: Path
    label: str
    split: str
    group_id: str | None = None
    pair_id: str | None = None


def _check_fields(fields, context):
    if len(fields) != len(set(fields)):
        raise ValueError(f"{context}: duplicate field names.")
    missing = set(_REQUIRED_FIELDS).difference(fields)
    if missing:
        raise ValueError(f"{context}: missing fields {', '.join(sorted(missing))}.")


def _rows(data):
    if isinstance(data, pd.DataFrame):
        _check_fields(data.columns, "Classification DataFrame")
        for index, values in enumerate(data.to_dict("records"), 1):
            yield values, Path.cwd(), f"Classification DataFrame row {index}"
        return
    if isinstance(data, (str, PathLike)):
        path = Path(data).expanduser().resolve(strict=True)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            _check_fields(reader.fieldnames or (), str(path))
            for values in reader:
                context = f"{path} line {reader.line_num}"
                if None in values or any(value is None for value in values.values()):
                    raise ValueError(f"{context}: expected a field for every CSV column.")
                yield values, path.parent, context
        return
    if isinstance(data, Sequence):
        for index, item in enumerate(data, 1):
            values = asdict(item) if isinstance(item, VisionClassificationExample) else item
            yield values, Path.cwd(), f"Classification example {index}"
        return
    raise TypeError("Classification data must be a CSV path, DataFrame, or example sequence.")


def _text(value, field, context):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context}: {field} must be a non-empty string.")
    return value.strip()


def _identifier(value, field, context):
    if value is None or isinstance(value, str) and not value.strip():
        return None
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return None
    if isinstance(value, Integral) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, Real) and not isinstance(value, bool) and float(value).is_integer():
        return str(int(value))
    return _text(value, field, context)


def _example(values, base, context):
    if not isinstance(values, Mapping):
        raise ValueError(f"{context}: expected a classification example object.")
    _check_fields(values, context)
    image = values["image"]
    if not isinstance(image, PathLike):
        image = _text(image, "image", context)
    try:
        path = (base / Path(image).expanduser()).resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"{context}: image must reference an existing local file: {image!r}.") from exc
    if not path.is_file():
        raise ValueError(f"{context}: image must reference an existing local file: {image!r}.")
    split = normalize_split_name(_text(values["split"], "split", context))
    if split not in _SPLITS:
        raise ValueError(f"{context}: unsupported split {split!r}. Expected train, validation, or test.")
    return VisionClassificationExample(
        path, _text(values["label"], "label", context), split,
        _identifier(values.get("group_id"), "group_id", context),
        _identifier(values.get("pair_id"), "pair_id", context),
    )


def load_examples(data) -> tuple[VisionClassificationExample, ...]:
    """Load examples and reject duplicated images and group or pair leakage."""
    examples = []
    group_splits = {}
    image_assignments = {}
    pair_splits = {}
    pair_groups = {}
    for values, base, context in _rows(data):
        row = _example(values, base, context)
        if row.image in image_assignments:
            previous_label, previous_split = image_assignments[row.image]
            if previous_label != row.label:
                raise ValueError(f"{context}: image {str(row.image)!r} has conflicting labels {previous_label!r} and {row.label!r}.")
            if previous_split != row.split:
                raise ValueError(f"{context}: image {str(row.image)!r} crosses data splits.")
            raise ValueError(f"{context}: duplicate image {str(row.image)!r}.")
        image_assignments[row.image] = (row.label, row.split)
        if row.group_id is not None and group_splits.setdefault(row.group_id, row.split) != row.split:
            raise ValueError(f"{context}: group_id {row.group_id!r} crosses data splits.")
        if row.pair_id is not None:
            if pair_splits.setdefault(row.pair_id, row.split) != row.split:
                raise ValueError(f"{context}: pair_id {row.pair_id!r} crosses data splits.")
            if row.group_id is not None and pair_groups.setdefault(row.pair_id, row.group_id) != row.group_id:
                raise ValueError(f"{context}: pair_id {row.pair_id!r} crosses groups.")
        examples.append(row)
    if not examples:
        raise ValueError("Classification data contains no examples.")
    return tuple(examples)


def validate_examples(rows, label2id, target, rivals) -> tuple[VisionClassificationExample, ...]:
    """Validate native classes and require one target and one rival per declared pair."""
    examples = tuple(rows)
    target = {target} if isinstance(target, str) else set(target)
    rivals = {rivals} if isinstance(rivals, str) else set(rivals)
    if not target or not rivals or target.intersection(rivals):
        raise ValueError("Expected distinct, non-empty target and rival class sets.")
    unknown = (target | rivals).difference(label2id)
    if unknown:
        raise ValueError(f"Configured classes absent from the classifier label map: {sorted(unknown)}.")
    pairs = defaultdict(list)
    for row in examples:
        if row.label not in label2id:
            raise ValueError(f"Image {str(row.image)!r} has unknown classifier label {row.label!r}.")
        if row.pair_id is not None:
            pairs[row.pair_id].append(row.label)
    for pair_id, labels in pairs.items():
        if len(labels) != 2 or sum(label in target for label in labels) != 1 or sum(label in rivals for label in labels) != 1:
            raise ValueError(f"pair_id {pair_id!r} must contain exactly one target and one counterfactual image.")
    return examples
