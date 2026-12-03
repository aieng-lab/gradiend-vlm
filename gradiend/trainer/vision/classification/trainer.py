"""One-pole GRADIEND training on image classifiers."""

from collections import defaultdict, deque
from copy import deepcopy
import json
from math import isfinite, sqrt
from pathlib import Path

import pandas as pd
import torch

from gradiend.trainer.core.arguments import TrainingArguments
from gradiend.trainer.core.dataset import GradientTrainingDataset
from gradiend.trainer.core.signals import require_single_gradient_signal
from gradiend.trainer.core.unified_data import resolve_counterfactual_classes
from gradiend.trainer.trainer import Trainer
from gradiend.util import normalize_split_name
from gradiend.util.paths import resolve_classification_head_dir

from .config import VisionClassificationConfig
from .data import load_examples, validate_examples
from .evaluation import encoding_metrics, margin_metrics, score_shift, select_edit
from .model import VisionClassificationModelWithGradiend


_EDIT_FRACTIONS = (-0.10, -0.05, -0.01, -0.001, 0.001, 0.01, 0.05, 0.10)


class _ImageDataset:
    batch_size = 1

    def __init__(self, rows, model, target, rivals, *, fixed_label=False):
        self.model = model
        self.target = target
        self.fixed_label = fixed_label
        self.examples = (
            [(row, None) for row in rows]
            if fixed_label
            else [(row, rival) for rival in rivals for row in rows if row.label == target]
        )
        classes = [row.label for row, _ in self.examples]
        self.data = pd.DataFrame({"factual_id": classes, "feature_class_id": classes})

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        row, rival = self.examples[index]
        prepared = self.model.prepare_image(row.image)
        item = {
            "factual": self.model.with_label(prepared, self.target),
            "label": 1 if row.label == self.target else -1,
            "factual_id": row.label,
            "feature_class_id": row.label,
            "alternative_id": self.target if self.fixed_label else rival,
            "data_split": row.split,
        }
        if not self.fixed_label:
            item["alternative"] = self.model.with_label(prepared, rival)
            item["alternative_label"] = -1
        return item


def _limit_rows(rows, max_size):
    """Cap evaluation without slicing a pair or dropping a class by manifest order."""
    if max_size is None:
        return rows
    if type(max_size) is not int or max_size < 1:
        raise ValueError("max_size must be a positive integer")
    if max_size >= len(rows):
        return rows
    units = {}
    for index, row in enumerate(rows):
        key = ("row", index) if row.pair_id is None else ("pair", row.pair_id)
        units.setdefault(key, []).append(row)
    strata = defaultdict(deque)
    for unit in units.values():
        strata[frozenset(row.label for row in unit)].append(unit)
    selected = []
    missing = set().union(*strata)
    while missing:
        labels = min(
            (labels for labels in strata if labels & missing),
            key=lambda labels: (len(labels) / len(labels & missing), -len(labels)),
        )
        selected.extend(strata[labels].popleft())
        missing.difference_update(labels)
    if len(selected) > max_size:
        raise ValueError("max_size is too small to retain all classes and keep matched pairs intact")
    remaining = deque(units for units in strata.values() if units)
    while remaining:
        candidates = remaining.popleft()
        if len(candidates[0]) <= max_size - len(selected):
            selected.extend(candidates.popleft())
            if candidates:
                remaining.append(candidates)
    return selected


class VisionClassificationTrainer(Trainer):
    """Learn one target feature using label counterfactuals on fixed images."""

    def __init__(self, model, *, data, config: VisionClassificationConfig, args=None):
        if not isinstance(config, VisionClassificationConfig):
            raise TypeError("config must be a VisionClassificationConfig")
        if args is not None and not isinstance(args, TrainingArguments):
            raise TypeError("args must be a TrainingArguments instance")
        if args is None:
            args = TrainingArguments(
                source="both", target="diff", base_gradient_batch_size=1,
                convergent_metric="roc_auc", selection_metric="roc_auc",
            )
        if isinstance(model, Path):
            model = str(model)
        super().__init__(model, target_classes=list(config.target_classes), args=args)
        self.config = config
        self._examples = load_examples(data)
        self._classes = None
        self._rivals = ()
        self._classification_head_dir = self._find_classification_head()

    @property
    def default_model_with_gradiend_cls(self):
        return VisionClassificationModelWithGradiend

    @property
    def vision_classification_model_kwargs(self):
        return {"revision": self.config.revision, "base_model_dtype": self.config.base_model_dtype}

    @property
    def all_classes(self):
        return list(self._classes) if self._classes is not None else self.target_classes

    def _is_one_pole_config(self):
        return True

    def _head_source(self):
        source = self.base_model_path
        path = Path(source).expanduser()
        return str(path.resolve()) if path.is_dir() else source

    def _check_classification_head(self, directory):
        from .classification_head import CLASSIFICATION_HEAD_METADATA, classification_head_training_fingerprint

        marker = directory / CLASSIFICATION_HEAD_METADATA
        if not marker.is_file():
            raise ValueError(f"No fitted vision classification head found at {directory}")
        metadata = json.loads(marker.read_text(encoding="utf-8"))
        if not isinstance(metadata, dict) or metadata.get("schema_version") != 1:
            raise ValueError(f"Unsupported classification head metadata at {marker}")
        if metadata["base_model"] != self._head_source() or metadata["revision"] != self.config.revision:
            raise ValueError(f"The fitted classification head at {directory} uses a different source checkpoint")
        labels = sorted({row.label for row in self._examples})
        if metadata["labels"] != labels:
            raise ValueError(f"The fitted classification head at {directory} uses a different label set")
        if "training_fingerprint" not in metadata:
            raise ValueError(f"The fitted classification head at {directory} lacks a training fingerprint. Refit in a new directory.")
        if metadata["training_fingerprint"] != classification_head_training_fingerprint(self._examples, labels):
            raise ValueError(f"The fitted classification head at {directory} uses different training images or labels")

    def _find_classification_head(self):
        from .classification_head import CLASSIFICATION_HEAD_METADATA

        path = resolve_classification_head_dir(self.experiment_dir)
        if path is None:
            return None
        directory = Path(path).expanduser().resolve()
        source = Path(self._head_source())
        if source == directory or (source / "gradiend_context.json").is_file():
            return None
        if not (directory / CLASSIFICATION_HEAD_METADATA).is_file():
            return None
        self._check_classification_head(directory)
        return directory

    def resolve_custom_prediction_head_dir(self):
        directory = self._classification_head_dir
        return str(directory) if directory is not None else None

    def train_classification_head(
        self, output_path=None, *, use_cache=False, device=None, batch_size=16,
        num_train_epochs=5, learning_rate=1e-3, seed=0,
    ):
        """Fit the classifier head on training images, then use it for GRADIEND."""
        from .classification_head import train_classification_head

        path = resolve_classification_head_dir(self.experiment_dir, output_path)
        if path is None:
            raise ValueError("Specify output_path or TrainingArguments.experiment_dir to fit a classification head")
        directory = Path(path).expanduser().resolve()
        if directory == Path(self._head_source()).resolve():
            raise ValueError("Save the fitted head to a directory separate from the source checkpoint")
        labels = sorted({row.label for row in self._examples})
        label2id = {label: index for index, label in enumerate(labels)}
        rivals = resolve_counterfactual_classes(
            self.config.counterfactual_classes, available_classes=labels,
            positive_classes=self.target_classes,
        )
        validate_examples(self._examples, label2id, self.target_classes[0], rivals)
        if use_cache and directory.exists():
            self._check_classification_head(directory)
        else:
            train_classification_head(
                self._head_source(), self._examples, directory,
                label_names=labels, revision=self.config.revision, device=device, batch_size=batch_size,
                num_train_epochs=num_train_epochs, learning_rate=learning_rate, seed=seed,
            )
        self._release_in_memory_model()
        self._model_arg = self._base_model_arg
        self._model_manually_unloaded = False
        self._classes = None
        self._rivals = ()
        self._classification_head_dir = directory
        return str(directory)

    def get_feature_class_encoding_labels(self):
        return {
            name: 1.0 if name == self.target_classes[0] else -1.0 if name in self._rivals else 0.0
            for name in self.all_classes
        }

    def _configure_model(self, model):
        if not isinstance(model, VisionClassificationModelWithGradiend):
            raise TypeError("VisionClassificationTrainer requires a VisionClassificationModelWithGradiend")
        labels = dict(model.label2id)
        if labels != self._classes:
            if self._classes is not None:
                raise ValueError("The classifier label mapping differs from the trainer's original mapping")
            rivals = resolve_counterfactual_classes(
                self.config.counterfactual_classes, available_classes=list(labels),
                positive_classes=self.target_classes,
            )
            if not rivals:
                raise ValueError("One-pole image classification needs a rival label")
            self._examples = validate_examples(self._examples, labels, self.target_classes[0], rivals)
            self._rivals = tuple(rivals)
            self._classes = labels
        classes = {"target": self.target_classes[0], "rivals": list(self._rivals)}
        recorded = model.gradiend.kwargs.get("vision_classification_classes")
        if recorded is not None and recorded != classes:
            raise ValueError("The checkpoint uses a different target or rival class configuration")
        model.gradiend.kwargs["vision_classification_classes"] = classes
        model.set_feature_class_encoding_direction(self.get_feature_class_encoding_labels())

    def _resolve_training_args(self, overrides):
        args = super()._resolve_training_args(overrides)
        require_single_gradient_signal(signal=args.signal, signals=args.signals, context=type(self).__name__)
        if args.input_signal is not None or args.supervised_encoder or args.supervised_decoder:
            raise ValueError("Vision classification requires one parameter-gradient encoder-decoder signal")
        if (args.source, args.target) != ("both", "diff"):
            raise ValueError("Vision classification requires source='both' and target='diff'")
        if args.base_gradient_batch_size != 1:
            raise ValueError("Vision classification requires base_gradient_batch_size=1")
        if args.use_cached_gradients:
            raise ValueError("Vision classification requires use_cached_gradients=False")
        return args

    def _rows(self, split, max_size=None, *, evaluation=False):
        splits = [split] if isinstance(split, str) else split
        wanted = {normalize_split_name(name) for name in splits}
        available = {row.split for row in self._examples}
        if "all" in wanted:
            wanted = available
        if not wanted or wanted - available:
            raise ValueError(f"Requested image splits {sorted(wanted)} are unavailable; found {sorted(available)}")
        target = self.target_classes[0]
        labels = {target, *self._rivals} if evaluation else {target}
        rows = [row for row in self._examples if row.split in wanted and row.label in labels]
        if evaluation:
            rows = _limit_rows(rows, max_size)
        elif max_size is not None:
            if type(max_size) is not int or max_size < 1:
                raise ValueError("max_size must be a positive integer")
            rows = rows[:max_size]
        missing = labels - {row.label for row in rows}
        if missing:
            raise ValueError(f"Image splits {sorted(wanted)} lack examples for {sorted(missing)}")
        return rows

    def create_training_data(self, model_with_gradiend, *, split="train", batch_size=1, max_size=None, **kwargs):
        if batch_size != 1:
            raise ValueError("Vision classification computes one image gradient at a time")
        self._configure_model(model_with_gradiend)
        return _ImageDataset(
            self._rows(split, max_size), model_with_gradiend, self.target_classes[0], self._rivals,
        )

    def create_eval_data(
        self, model_with_gradiend, split="validation", source=None, max_size=None,
        pre_load_gradients=None, **kwargs,
    ):
        """Use the same target label for selector, tuner, and convergence monitoring."""
        self._configure_model(model_with_gradiend)
        if pre_load_gradients:
            raise ValueError("Vision classification requires pre_load_gradients=False")
        max_size = self._default_from_training_args(max_size, "encoder_eval_max_size")
        raw = _ImageDataset(
            self._rows(split, max_size, evaluation=True), model_with_gradiend,
            self.target_classes[0], self._rivals, fixed_label=True,
        )
        return self.create_gradient_training_dataset(raw, model_with_gradiend, source="factual", target=None)

    def create_gradient_training_dataset(
        self, training_data, model_with_gradiend, *, source="both", target="diff",
        use_cached_gradients=False, cache_dir=None, **kwargs,
    ):
        if cache_dir is not None or use_cached_gradients:
            raise ValueError("Vision classification gradient caching is unavailable")
        return GradientTrainingDataset(
            training_data, model_with_gradiend.gradient_creator, source=source, target=target,
            **{key: kwargs[key] for key in ("dtype", "device", "timing_steps", "timing_label", "signal", "signals")
               if key in kwargs},
        )

    def _analyze_encoder(
        self, model_with_gradiend, split="test", max_size=None, neutral_data_df=None, **kwargs,
    ):
        if kwargs.get("source") not in (None, "factual", "both"):
            raise ValueError("Vision classification encoder evaluation always uses the fixed target label")
        if neutral_data_df is not None:
            raise ValueError("Supply labeled target and rival images in the classification manifest")
        if kwargs.get("pre_load_gradients"):
            raise ValueError("Vision classification requires pre_load_gradients=False")
        self._configure_model(model_with_gradiend)
        target = self.target_classes[0]
        records = []
        for row in self._rows(split, max_size, evaluation=True):
            prepared = model_with_gradiend.prepare_image(row.image)
            fixed = model_with_gradiend.gradient_creator(model_with_gradiend.with_label(prepared, target))
            fixed_score = model_with_gradiend.encode(fixed, return_float=True)
            del fixed
            true_score = fixed_score
            if row.label != target:
                true = model_with_gradiend.gradient_creator(model_with_gradiend.with_label(prepared, row.label))
                true_score = model_with_gradiend.encode(true, return_float=True)
                del true
            records.append({
                "encoded": fixed_score, "encoded_true_label": true_score,
                "label": 1 if row.label == target else -1,
                "source_id": row.label, "target_id": target, "feature_class_id": row.label,
                "type": "training", "data_split": row.split, "image": str(row.image),
                "group_id": row.group_id, "pair_id": row.pair_id,
            })
        return pd.DataFrame.from_records(records)

    def evaluate_encoder(self, model_with_gradiend=None, encoder_df=None, *args, return_df=False, **kwargs):
        """Report fixed-target detection and a true-label diagnostic."""
        if encoder_df is not None and self._classes is None:
            adapter = self.get_model() if model_with_gradiend is None else model_with_gradiend
            self._configure_model(adapter)
        result = super().evaluate_encoder(model_with_gradiend, encoder_df, *args, return_df=True, **kwargs)
        frame = result["encoder_df"]
        pair_ids = frame["pair_id"].astype(object).where(frame["pair_id"].notna(), None).tolist()
        labels = frame["source_id"].tolist()
        target = self.target_classes[0]
        for name, column in (("fixed_label", "encoded"), ("true_label", "encoded_true_label")):
            result[name] = encoding_metrics(labels, pair_ids, frame[column], target, self._rivals)
        if not return_df:
            del result["encoder_df"]
        return result

    def _get_decoder_eval_dataframe(self, *args, **kwargs):
        raise NotImplementedError("Use evaluate_decoder() for classification margins")

    def _get_decoder_eval_targets(self):
        self._configure_model(self.get_model())
        return {name: [name] for name in (*self.target_classes, *self._rivals)}

    def _decoder_batches(self, adapter, rows):
        size = self._default_from_training_args(None, "eval_batch_size", fallback=32)
        for start in range(0, len(rows), size):
            prepared = [adapter.prepare_image(row.image) for row in rows[start:start + size]]
            yield {key: torch.cat([item[key] for item in prepared]) for key in prepared[0]}

    def _score_batches(self, adapter, base_model, rows, batches):
        target = self.target_classes[0]
        target_id = adapter.label2id[target]
        rival_ids = [adapter.label2id[rival] for rival in self._rivals]
        margins = []
        for batch in batches:
            logits = adapter.score_prepared(batch, base_model=base_model).double()
            margins.append(logits[:, target_id] - logits[:, rival_ids].logsumexp(dim=-1))
        return margin_metrics(rows, torch.cat(margins).numpy(), target, self._rivals)

    def evaluate_base_model(self, model=None, *, split="test", max_size=None):
        """Evaluate an unmodified or temporarily edited image classifier."""
        adapter = self.get_model()
        self._configure_model(adapter)
        rows = self._rows(split, max_size, evaluation=True)
        return self._score_batches(adapter, model, rows, self._decoder_batches(adapter, rows))

    @staticmethod
    @torch.no_grad()
    def _mapped_weight_norm(adapter):
        squared_norm = 0.0
        for name, mapping in adapter.gradiend.param_map.items():
            weights = adapter.param_lookup[name].flatten()
            if mapping["repr"] == "indices":
                weights = weights[mapping["indices"].to(weights.device)]
            elif mapping["repr"] == "mask":
                weights = weights[mapping["mask"].flatten().to(weights.device).bool()]
            elif mapping["repr"] != "all":
                raise ValueError(f"Unknown parameter representation for {name!r}")
            squared_norm += weights.float().square().sum().item()
        norm = sqrt(squared_norm)
        if not isfinite(norm) or norm <= 0:
            raise ValueError("The mapped classifier weights need a finite positive L2 norm")
        return norm

    @staticmethod
    def _unit_decoder_update(adapter, feature_factor):
        update = adapter.intervention_update_vector(value=1.0, feature_factor=feature_factor).float()
        norm = update.norm().item()
        if not isfinite(norm):
            raise ValueError("Decoder returned a non-finite weight update")
        return update / norm if norm > 0 else update

    def decoder_update(self, signed_fraction, feature_factor):
        """Return the exact normalized update used by the decoder sweep."""
        if not isfinite(signed_fraction) or not isfinite(feature_factor):
            raise ValueError("Edit fraction and decoder factor must be finite")
        adapter = self.get_model()
        return self._unit_decoder_update(adapter, feature_factor) * (
            signed_fraction * self._mapped_weight_norm(adapter)
        )

    def evaluate_decoder(self, signed_fractions=None, feature_factors=None, *, max_size=None):
        """Select a norm-scaled edit on validation, then evaluate that edit on test."""
        fractions = tuple(_EDIT_FRACTIONS if signed_fractions is None else signed_fractions)
        factors = tuple((-1.0, 1.0) if feature_factors is None else feature_factors)
        if not fractions or any(not isfinite(value) or value == 0 for value in fractions):
            raise ValueError("signed_fractions must contain finite nonzero numbers")
        if not factors or any(not isfinite(value) for value in factors):
            raise ValueError("feature_factors must contain finite numbers")
        adapter = self.get_model()
        self._configure_model(adapter)
        validation = self._rows("validation", max_size, evaluation=True)
        test = self._rows("test", max_size, evaluation=True)
        reference = self._mapped_weight_norm(adapter)
        validation_batches = list(self._decoder_batches(adapter, validation))
        baseline = self._score_batches(adapter, None, validation, validation_batches)
        grid = []
        for factor in sorted(set(factors)):
            direction = self._unit_decoder_update(adapter, factor)
            for fraction in sorted(set(fractions)):
                update = direction * (fraction * reference)
                with adapter.intervene(value=fraction, signal="gradient", update_vector=update):
                    scores = self._score_batches(adapter, None, validation, validation_batches)
                grid.append({
                    "signed_fraction": fraction, "feature_factor": factor,
                    "weight_edit_l2": update.norm().item(), **scores, **score_shift(baseline, scores),
                })
        del validation_batches
        selected = select_edit(grid, baseline["balanced_accuracy"])
        test_batches = list(self._decoder_batches(adapter, test))
        test_baseline = self._score_batches(adapter, None, test, test_batches)
        test_edited = None
        if selected is not None:
            fraction, factor = selected["signed_fraction"], selected["feature_factor"]
            with adapter.intervene(value=fraction, signal="gradient", update_vector=self.decoder_update(fraction, factor)):
                scores = self._score_batches(adapter, None, test, test_batches)
            test_edited = {**scores, **score_shift(test_baseline, scores)}
        return {
            "baseline": baseline, "grid": grid, "selected": selected,
            "test": {"baseline": test_baseline, "edited": test_edited},
        }

    def evaluate(self, *, kwargs_encoder=None, kwargs_decoder=None, **kwargs):
        return {
            "encoder": self.evaluate_encoder(**{**(kwargs_encoder or {}), **kwargs}),
            "decoder": self.evaluate_decoder(**{**(kwargs_decoder or {}), **kwargs}),
        }

    def rewrite_base_model(self, decoder_results, *, output_dir=None):
        """Export the validation-selected edit without modifying the loaded weights."""
        selected = decoder_results["selected"]
        if selected is None:
            raise ValueError("No validation edit qualified for rewriting")
        adapter = self.get_model()
        fraction, factor = selected["signed_fraction"], selected["feature_factor"]
        if isinstance(output_dir, str) and not output_dir.strip():
            raise ValueError("output_dir must be a non-empty path")
        directory = None if output_dir is None else Path(output_dir).resolve()
        checkpoint_paths = (self.model_path, self.base_model_path, adapter.base_model.name_or_path)
        if directory is not None and any(
            isinstance(path, (str, Path)) and path and Path(path).resolve() == directory
            for path in checkpoint_paths
        ):
            raise ValueError("Export the rewritten classifier to a separate directory")
        with adapter.intervene(value=fraction, signal="gradient", update_vector=self.decoder_update(fraction, factor)):
            if directory is None:
                return deepcopy(adapter.base_model)
            adapter.base_model.save_pretrained(directory)
            adapter.processor.save_pretrained(directory)
        return str(directory)
