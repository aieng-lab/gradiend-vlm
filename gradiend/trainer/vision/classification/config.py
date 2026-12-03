"""Configuration for features learned from image-classification targets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


def _class_names(value, field):
    if isinstance(value, str):
        value = (value,)
    if not isinstance(value, (list, tuple)) or not value or any(
        not isinstance(name, str) or not name.strip() for name in value
    ):
        raise ValueError(f"{field} must contain non-empty class names.")
    names = tuple(name.strip() for name in value)
    if len(set(names)) != len(names):
        raise ValueError(f"{field} must not contain duplicate class names.")
    return names


@dataclass(frozen=True)
class VisionClassificationConfig:
    """Name the positive and rival classes using the base classifier's label names."""

    target_classes: tuple[str, ...]
    counterfactual_classes: tuple[str, ...] | Literal["all"]
    revision: str | None = None
    base_model_dtype: str | None = None

    def __post_init__(self):
        target = _class_names(self.target_classes, "target_classes")
        if len(target) != 1:
            raise ValueError("target_classes must contain exactly one target class for one-pole training.")
        rivals = (
            "all" if isinstance(self.counterfactual_classes, str) and self.counterfactual_classes == "all"
            else _class_names(self.counterfactual_classes, "counterfactual_classes")
        )
        if rivals != "all" and target[0] in rivals:
            raise ValueError("target_classes and counterfactual_classes must be disjoint.")
        object.__setattr__(self, "target_classes", target)
        object.__setattr__(self, "counterfactual_classes", rivals)
        if self.revision is not None and (not isinstance(self.revision, str) or not self.revision.strip()):
            raise ValueError("revision must be a non-empty revision string when provided.")
        if self.base_model_dtype not in (None, "bfloat16", "float32"):
            raise ValueError("base_model_dtype must be 'bfloat16' or 'float32' when provided.")
