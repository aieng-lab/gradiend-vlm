"""A backbone-parameter GRADIEND adapter for native image classifiers."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from numbers import Integral
from os import PathLike
from pathlib import Path

from PIL import Image, ImageOps
import torch
from torch import nn

from gradiend.model.core.backbone import _filter_params_by_include
from gradiend.model.model_with_gradiend import ModelWithGradiend
from gradiend.signal_space import resolve_signal_training_plan, scope_params
from gradiend.trainer.core.signals import SignalScope
from gradiend.util import unwrap_model

from .data import VisionClassificationExample


_BASE_MODEL_DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32}
_CHECKPOINT_SETTINGS = "vision_classification"
_PROCESSOR_DIR = "processor"


@dataclass(frozen=True)
class _ModelSettings:
    revision: str | None
    resolved_revision: str | None
    base_model_dtype: str
    labels: tuple[str, ...]


def _label_names(model) -> tuple[str, ...]:
    config = unwrap_model(model).config
    if getattr(config, "problem_type", None) not in (None, "single_label_classification"):
        raise ValueError("The image-classification adapter requires a single-label classifier.")
    mapping = getattr(config, "id2label", None)
    if not isinstance(mapping, Mapping):
        raise ValueError("An image classifier must expose an id2label mapping.")
    labels = {}
    for index, name in mapping.items():
        if not isinstance(index, Integral) or isinstance(index, bool) or not isinstance(name, str) or not name.strip():
            raise ValueError("Classifier id2label must map integer IDs to non-empty label names.")
        labels[int(index)] = name
    if len(labels) < 2 or set(labels) != set(range(config.num_labels)) or len(set(labels.values())) != len(labels):
        raise ValueError("Classifier labels must be unique and have consecutive IDs starting at zero.")
    names = tuple(labels[index] for index in range(len(labels)))
    reverse = getattr(config, "label2id", None)
    if reverse is not None:
        if not isinstance(reverse, Mapping) or any(
            not isinstance(index, Integral) or isinstance(index, bool) for index in reverse.values()
        ) or reverse != {name: index for index, name in enumerate(names)}:
            raise ValueError("Classifier label2id must be the integer-valued inverse of id2label.")
    return names


def _backbone_parameters(model):
    model = unwrap_model(model)
    backbone = getattr(model, "base_model", None)
    if not isinstance(backbone, nn.Module) or backbone is model:
        raise ValueError("The image classifier must expose a separate Hugging Face base_model backbone.")
    identities = {id(parameter) for parameter in backbone.parameters()}
    parameters = OrderedDict(
        (name, parameter) for name, parameter in model.named_parameters() if id(parameter) in identities
    )
    if not parameters or len(parameters) == sum(1 for _ in model.parameters()):
        raise ValueError("The image classifier must expose both backbone and separate prediction-head parameters.")
    return parameters


class VisionClassificationModelWithGradiend(ModelWithGradiend):
    """Create task gradients through a frozen native classification head."""

    def __init__(self, base_model, gradiend, processor, settings: _ModelSettings, **kwargs):
        eligible = _backbone_parameters(base_model)
        if gradiend.signal_kind != "gradient":
            raise ValueError("Image classification currently supports the parameter-gradient signal.")
        outside = set(gradiend.param_map).difference(eligible)
        if outside:
            raise ValueError(f"Image-classification map contains non-backbone parameters: {sorted(outside)}.")
        labels = _label_names(base_model)
        if labels != settings.labels:
            raise ValueError("Base classifier labels differ from the saved image-classification settings.")
        super().__init__(base_model, gradiend, **kwargs)
        self.processor = processor
        self._settings = settings
        self.id2label = dict(enumerate(labels))
        self.label2id = {name: index for index, name in self.id2label.items()}
        self.base_model.eval()

    @property
    def gradient_creator(self):
        creator = super().gradient_creator
        return self.forward if creator is self else creator

    def train(self, mode: bool = True):
        super().train(mode)
        # Evaluation mode keeps dropout and normalization deterministic while differentiating the task.
        self.base_model.eval()
        return self

    def to(self, device=None, *, torch_dtype=None):
        if device is not None:
            super().to(device)
        if torch_dtype is not None:
            self.gradiend.to(torch_dtype=torch_dtype)
        return self

    def prepare_image(self, image) -> dict[str, torch.Tensor]:
        """Use the checkpoint image processor to produce one CPU image batch."""
        if isinstance(image, Image.Image):
            pixels = ImageOps.exif_transpose(image).convert("RGB")
        else:
            with Image.open(image) as opened:
                pixels = ImageOps.exif_transpose(opened).convert("RGB")
        with self.exclusive_base_gradient_access():
            inputs = dict(self.processor(images=pixels, return_tensors="pt"))
        pixel_values = inputs.get("pixel_values")
        if not isinstance(pixel_values, torch.Tensor) or pixel_values.ndim != 4 or pixel_values.shape[0] != 1:
            raise ValueError("The image processor must return pixel_values for one image.")
        return inputs

    def with_label(self, prepared, label: str) -> dict[str, torch.Tensor]:
        """Attach the same native categorical target to each image in a batch."""
        if label not in self.label2id:
            raise ValueError(f"Unknown classifier label {label!r}.")
        pixels = prepared["pixel_values"]
        labels = torch.full((pixels.shape[0],), self.label2id[label], dtype=torch.long, device=pixels.device)
        return {**prepared, "labels": labels}

    @staticmethod
    def _inputs_on_model(model, prepared):
        parameter = next(model.parameters())
        return {
            name: tensor.to(device=parameter.device, dtype=parameter.dtype)
            if tensor.is_floating_point() else tensor.to(device=parameter.device)
            for name, tensor in prepared.items()
        }

    def _place_inputs_for_base_forward(self, batch):
        return self._inputs_on_model(self._get_base_forward_model(), batch)

    def _logits(self, model, prepared):
        inputs = self._inputs_on_model(model, {name: tensor for name, tensor in prepared.items() if name != "labels"})
        logits = model(**inputs, return_dict=True).logits
        expected_shape = (prepared["pixel_values"].shape[0], len(self.id2label))
        if logits.shape != expected_shape:
            raise ValueError(f"Expected native classifier logits of shape {expected_shape}, got {tuple(logits.shape)}.")
        return logits.float()

    def forward(self, prepared, *, target_device=None, return_dict=False):
        with self.exclusive_base_gradient_access(), torch.enable_grad():
            model = self._get_base_forward_model()
            labels = prepared.get("labels")
            if not isinstance(labels, torch.Tensor) or labels.dtype != torch.long:
                raise ValueError("Image-classification parameter gradients need categorical torch.long labels.")
            self._zero_base_grad()
            try:
                logits = self._logits(model, prepared)
                loss = nn.functional.cross_entropy(logits, labels.to(logits.device))
                if not bool(loss.isfinite()):
                    raise ValueError("Image-classification parameter gradients need a finite categorical loss.")
                loss.backward()
                return self.gradiend.extract_gradients(
                    model, return_dict=return_dict,
                    target_device=self.gradiend.device_encoder if target_device is None else target_device,
                )
            finally:
                self._zero_base_grad()

    def create_gradients(self, example, return_dict=False, *, target_device=None, row_id=None):
        """Differentiate a row's true label or a prepared replacement label."""
        with self.exclusive_base_gradient_access():
            prepared = self.with_label(self.prepare_image(example.image), example.label)
            return self.forward(prepared, target_device=target_device, return_dict=return_dict)

    def encode(self, input, label=None, return_float=False):
        if isinstance(input, VisionClassificationExample):
            input = self.create_gradients(input)
        return super().encode(input, label=label, return_float=return_float)

    @torch.no_grad()
    def score_prepared(self, prepared, *, base_model=None) -> torch.Tensor:
        """Return native CPU float32 logits of shape [batch, num_classes]."""
        with self.exclusive_base_gradient_access():
            native_model = self._get_base_forward_model()
            model = native_model if base_model is None else base_model
            if model is not native_model and _label_names(model) != self._settings.labels:
                raise ValueError("Override classifier labels must match the adapter's native class order.")
            training = model.training
            model.eval()
            try:
                logits = self._logits(model, prepared)
                if not bool(logits.isfinite().all()):
                    raise ValueError("Image classifier produced non-finite logits.")
                return logits.cpu()
            finally:
                model.train(training)

    def score_image(self, image, *, base_model=None) -> torch.Tensor:
        return self.score_prepared(self.prepare_image(image), base_model=base_model)[0]

    @contextmanager
    def intervene(self, value, *args, **kwargs):
        """Apply a scoped rewrite and restore all touched weights exactly on exit."""
        with self.exclusive_base_gradient_access():
            snapshot = []
            if float(value) != 0.0 or kwargs.get("update_vector") is not None:
                # The core context already snapshots reduced-precision weights.
                for name in self.gradiend.param_map:
                    parameter = self.param_lookup[name]
                    if parameter.dtype in (torch.float32, torch.float64):
                        snapshot.append((parameter, parameter.detach().clone()))
            try:
                with super().intervene(value, *args, **kwargs) as metadata:
                    yield metadata
            finally:
                with torch.no_grad():
                    for parameter, original in snapshot:
                        parameter.copy_(original)

    def _save_model(self, save_directory, **kwargs):
        self.processor.save_pretrained(Path(save_directory) / _PROCESSOR_DIR)
        self.gradiend.kwargs[_CHECKPOINT_SETTINGS] = asdict(self._settings)

    @classmethod
    def from_pretrained(cls, load_directory, **kwargs):
        args = kwargs.get("training_args")
        argument_map = args.get("param_map") if isinstance(args, dict) else getattr(args, "param_map", None)
        if kwargs.get("param_map") or argument_map:
            raise ValueError("Use TrainingArguments.signal_scope for image-classification parameter selection.")
        definition = kwargs.get("feature_definition")
        if definition is None:
            definition = kwargs.get("definition")
        for name, value in getattr(definition, "vision_classification_model_kwargs", {}).items():
            kwargs.setdefault(name, value)
        if isinstance(load_directory, PathLike):
            load_directory = str(load_directory)
        return super().from_pretrained(load_directory, **kwargs)

    @classmethod
    def _load_model(
        cls, load_directory, base_model_id=None, gradiend_kwargs=None, base_model=None, *,
        processor=None, revision=None, base_model_dtype=None, base_model_device_map=None,
        trust_remote_code=False, **kwargs,
    ):
        if base_model_device_map not in (None, False):
            raise ValueError("The image-classification adapter supports a single base-model device.")
        if trust_remote_code:
            raise ValueError("The image-classification adapter uses native Transformers models.")
        if base_model_dtype is not None and base_model_dtype not in _BASE_MODEL_DTYPES:
            raise ValueError(f"base_model_dtype must be one of {tuple(_BASE_MODEL_DTYPES)}.")

        settings = None
        if base_model_id is not None:
            try:
                settings = _ModelSettings(**gradiend_kwargs[_CHECKPOINT_SETTINGS])
                settings = replace(settings, labels=tuple(settings.labels))
            except (KeyError, TypeError) as exc:
                raise ValueError(f"Checkpoint {load_directory!r} lacks valid image-classification settings.") from exc
            if settings.base_model_dtype not in _BASE_MODEL_DTYPES:
                raise ValueError("The checkpoint specifies an unsupported image classifier dtype.")
            if base_model_dtype is not None and base_model_dtype != settings.base_model_dtype:
                raise ValueError(f"Requested base_model_dtype={base_model_dtype!r} conflicts with the checkpoint.")
            if revision is not None and revision not in (settings.revision, settings.resolved_revision):
                raise ValueError(f"Requested revision {revision!r} conflicts with the checkpoint.")
            if processor is not None:
                raise ValueError("The image-classification checkpoint already contains its processor.")
            processor_path = Path(load_directory) / _PROCESSOR_DIR
            if not processor_path.is_dir():
                raise FileNotFoundError(f"Image-classification checkpoint processor is missing at {processor_path}.")
            processor_revision = None
            model_path, model_revision = base_model_id, settings.resolved_revision
        else:
            model_path = load_directory if isinstance(load_directory, str) else load_directory.name_or_path
            model_revision = revision
            processor_path, processor_revision = model_path, revision

        if base_model is None and not isinstance(load_directory, str):
            base_model = load_directory
        requested_dtype = settings.base_model_dtype if settings is not None else base_model_dtype
        if base_model is None:
            from transformers import AutoModelForImageClassification

            base_model, loading = AutoModelForImageClassification.from_pretrained(
                model_path, revision=model_revision, torch_dtype=_BASE_MODEL_DTYPES[requested_dtype or "float32"],
                output_loading_info=True,
            )
            head_parameters = set(dict(base_model.named_parameters())).difference(_backbone_parameters(base_model))
            missing_head = head_parameters.intersection(loading["missing_keys"])
            if missing_head:
                raise ValueError(
                    f"The checkpoint is missing native classifier-head parameters: {sorted(missing_head)}. "
                    "Call VisionClassificationTrainer.train_classification_head() to fit a head on your images."
                )
        elif settings is not None:
            if base_model.name_or_path != base_model_id:
                raise ValueError(f"Image-classification checkpoint expects base model {base_model_id!r}.")
            if model_revision is not None and getattr(base_model.config, "_commit_hash", None) != model_revision:
                raise ValueError(f"Image-classification checkpoint expects base model revision {model_revision!r}.")
        if getattr(base_model, "hf_device_map", None):
            raise ValueError("The image-classification adapter supports a single base-model device.")
        observed_dtype = str(next(base_model.parameters()).dtype).removeprefix("torch.")
        if observed_dtype not in _BASE_MODEL_DTYPES or requested_dtype is not None and observed_dtype != requested_dtype:
            raise ValueError(f"Unexpected image classifier dtype {observed_dtype!r} for requested dtype {requested_dtype!r}.")
        if settings is None:
            resolved_revision = getattr(base_model.config, "_commit_hash", None) or revision
            settings = _ModelSettings(revision, resolved_revision, observed_dtype, _label_names(base_model))
            processor_revision = resolved_revision
        if processor is None:
            from transformers import AutoImageProcessor

            processor = AutoImageProcessor.from_pretrained(processor_path, revision=processor_revision)
        return base_model, processor, settings

    @classmethod
    def _create_gradiend(cls, base_model, load_directory, *, signal_plan=None, params=None, **kwargs):
        if signal_plan is None:
            signal_plan = resolve_signal_training_plan(base_model)
        space = signal_plan.single_space
        if space.kind != "gradient" or signal_plan.input_space is not None:
            raise ValueError("Image classification currently supports the parameter-gradient signal.")
        parameters = _backbone_parameters(base_model)
        patterns = scope_params(space.scope, base_model=base_model)
        if params is not None and patterns is not None and tuple(params) != patterns:
            raise ValueError("params conflicts with signal_scope.params.")
        if patterns is None:
            patterns = params
        if patterns is not None:
            for pattern in patterns:
                if not _filter_params_by_include(parameters, [pattern]):
                    raise ValueError(f"Parameter filter {pattern!r} matches nothing in the image classifier backbone.")
            parameters = _filter_params_by_include(parameters, list(patterns))
        weight_scope = SignalScope.from_values(params=list(parameters), mode="full")
        signal_plan = replace(signal_plan, spaces=(replace(space, scope=weight_scope),), scope=weight_scope)
        return super()._create_gradiend(
            base_model, load_directory, signal_plan=signal_plan,
            **{
                name: kwargs[name] for name in (
                    "device_encoder", "device_decoder", "torch_dtype", "latent_dim", "activation_encoder",
                    "activation_decoder", "bias_encoder", "bias_decoder", "init_fan_in_floor", "gradiend_split",
                    "pre_prune_config",
                ) if name in kwargs
            },
        )
