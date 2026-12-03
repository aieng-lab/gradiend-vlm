"""Paired image classification, gradient and evaluation tests with a local tiny ViT."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
import torch
from torch.nn import functional as F

from gradiend import Signal, SignalScope, TrainingArguments, VisionClassificationConfig, VisionClassificationTrainer
from gradiend.trainer.vision.classification.data import VisionClassificationExample, load_examples, validate_examples
from gradiend.trainer.vision.classification.evaluation import encoding_metrics, margin_metrics, score_shift, select_edit
from gradiend.trainer.vision.classification.model import VisionClassificationModelWithGradiend


LABELS = {"no_hat": 0, "other": 1, "hat": 2}
PARAMETER = "vit.encoder.layer.0.attention.output.dense.weight"
CONFIG = VisionClassificationConfig(target_classes=("hat",), counterfactual_classes=("no_hat",))


@pytest.fixture
def photo_rows(tmp_path):
    images = pytest.importorskip("PIL.Image")
    draw_image = pytest.importorskip("PIL.ImageDraw")
    rows = []
    for split_index, split in enumerate(("train", "validation", "test")):
        for subject in range(2):
            group = f"{split}-{subject}"
            for label in ("hat", "no_hat"):
                filename = f"{group}-{label}.png"
                image = images.new("RGB", (16, 16), (80 + 20 * subject, 95 + 20 * split_index, 120))
                draw = draw_image.Draw(image)
                draw.ellipse((4, 4, 12, 14), fill=(210, 140, 100))
                if label == "hat":
                    draw.rectangle((3, 3, 13, 6), fill=(15, 50 + subject * 10, 135))
                image.save(tmp_path / filename)
                rows.append({"image": filename, "label": label, "split": split, "group_id": group, "pair_id": group})
    return rows


@pytest.fixture
def manifest(tmp_path, photo_rows):
    path = tmp_path / "pairs.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(photo_rows[0]))
        writer.writeheader()
        writer.writerows(photo_rows)
    return path


def write_vit_checkpoint(path, *, classifier=True, layers=1):
    pytest.importorskip("PIL.Image")
    from transformers import ViTConfig, ViTForImageClassification, ViTImageProcessor, ViTModel

    config = ViTConfig(
        image_size=16, patch_size=8, num_channels=3, hidden_size=8, num_hidden_layers=layers,
        num_attention_heads=2, intermediate_size=16, num_labels=len(LABELS),
        id2label={index: label for label, index in LABELS.items()}, label2id=LABELS,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        model = ViTForImageClassification(config) if classifier else ViTModel(config, add_pooling_layer=False)
        model.save_pretrained(path)
    ViTImageProcessor(size={"height": 16, "width": 16}).save_pretrained(path)
    return path


@pytest.fixture
def checkpoint(tmp_path):
    return write_vit_checkpoint(tmp_path / "classifier")


def training_args(*, params=(PARAMETER,), **kwargs):
    scope = None if params is None else SignalScope.from_values(params=list(params))
    return TrainingArguments(
        signal=Signal.gradient(), signal_scope=scope,
        source="both", target="diff", base_gradient_batch_size=1,
        use_cache=False, use_cached_gradients=False, seed=5, **kwargs,
    )


def load_adapter(checkpoint, **kwargs):
    return VisionClassificationModelWithGradiend.from_pretrained(str(checkpoint), device="cpu", **kwargs)


def test_manifest_resolves_paths_and_accepts_the_same_csv_dataframe_and_examples(tmp_path, manifest, photo_rows, monkeypatch):
    csv_rows = load_examples(manifest)
    assert len(csv_rows) == 12
    assert csv_rows[0] == VisionClassificationExample(tmp_path / "train-0-hat.png", "hat", "train", "train-0", "train-0")
    monkeypatch.chdir(tmp_path)
    assert load_examples(pd.DataFrame(photo_rows)) == csv_rows
    assert load_examples(csv_rows) == csv_rows
    assert validate_examples(csv_rows, LABELS, "hat", ("no_hat",)) == csv_rows
    without_groups = pd.DataFrame(photo_rows).drop(columns=["group_id", "pair_id"])
    assert all(example.group_id is None and example.pair_id is None for example in load_examples(without_groups))


@pytest.mark.parametrize(
    ("row_index", "change", "message"),
    [
        (0, {"image": "missing.png"}, "existing local file"),
        (1, {"image": "train-0-hat.png", "label": "hat"}, "duplicate image"),
        (1, {"image": "train-0-hat.png"}, "conflicting labels"),
        (1, {"split": "validation"}, "group_id.*crosses data splits"),
        (1, {"group_id": "train-someone-else"}, "pair_id.*crosses groups"),
        (0, {"split": "development"}, "unsupported split"),
    ],
)
def test_manifest_rejects_invalid_paths_and_leakage(tmp_path, photo_rows, monkeypatch, row_index, change, message):
    monkeypatch.chdir(tmp_path)
    photo_rows[row_index].update(change)
    with pytest.raises(ValueError, match=message):
        load_examples(photo_rows)


def test_native_label_names_and_complete_pairs_are_checked(manifest):
    examples = load_examples(manifest)
    first, second = examples[:2]
    unpaired_neutral = replace(second, label="other", pair_id=None)
    assert validate_examples((unpaired_neutral,), LABELS, "hat", ("no_hat",)) == (unpaired_neutral,)
    with pytest.raises(ValueError, match="unknown classifier label.*typo"):
        validate_examples((replace(first, label="typo"), second), LABELS, "hat", ("no_hat",))
    with pytest.raises(ValueError, match="Configured classes absent"):
        validate_examples((first, second), LABELS, "typo", ("no_hat",))
    for inputs in ((first,), (first, replace(second, label="hat")), (first, replace(second, label="other"))):
        with pytest.raises(ValueError, match="exactly one target and one counterfactual"):
            validate_examples(inputs, LABELS, "hat", ("no_hat",))


def test_training_pair_uses_one_image_and_native_classification_loss(checkpoint, manifest):
    args = training_args()
    adapter = load_adapter(checkpoint, training_args=args)
    trainer = VisionClassificationTrainer(str(checkpoint), data=manifest, config=CONFIG, args=args)
    [example, *rest] = trainer.create_training_data(adapter, split="train")
    assert len(rest) == 1
    factual, alternative = example["factual"], example["alternative"]

    torch.testing.assert_close(factual["pixel_values"], alternative["pixel_values"], rtol=0, atol=0)
    assert factual["labels"].item() == LABELS["hat"]
    assert alternative["labels"].item() == LABELS["no_hat"]

    base = adapter.base_model
    selected = dict(base.named_parameters())[PARAMETER]
    assert set(adapter.gradiend.param_map) == {PARAMETER}
    assert {name for name, parameter in base.named_parameters() if parameter.requires_grad} == {PARAMETER}
    native_logits = base(pixel_values=factual["pixel_values"]).logits
    expected, = torch.autograd.grad(F.cross_entropy(native_logits.float(), factual["labels"].reshape(-1)), selected)
    factual_gradient = adapter(factual)
    torch.testing.assert_close(factual_gradient, expected.flatten())
    assert not torch.allclose(factual_gradient, adapter(alternative))
    assert all(parameter.grad is None for parameter in base.parameters())

    image = load_examples(manifest)[0].image
    torch.testing.assert_close(adapter.score_image(image), native_logits.detach()[0].float())


def test_config_selects_all_native_rivals_for_one_target(checkpoint, manifest):
    with pytest.raises(ValueError, match="exactly one target class"):
        VisionClassificationConfig(target_classes=("hat", "other"), counterfactual_classes=("no_hat",))
    assert VisionClassificationConfig(target_classes=("hat",), counterfactual_classes=("all",)).counterfactual_classes == ("all",)

    args = training_args()
    config = VisionClassificationConfig(target_classes=("hat",), counterfactual_classes="all")
    adapter = load_adapter(checkpoint, training_args=args)
    trainer = VisionClassificationTrainer(str(checkpoint), data=manifest, config=config, args=args)

    pairs = list(trainer.create_training_data(adapter, split="train"))
    assert len(pairs) == 4
    assert {pair["factual"]["labels"].item() for pair in pairs} == {LABELS["hat"]}
    assert {pair["alternative"]["labels"].item() for pair in pairs} == {LABELS["no_hat"], LABELS["other"]}


def test_base_checkpoint_must_supply_native_classifier_head(checkpoint, tmp_path):
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    backbone_only = tmp_path / "backbone-only"
    classifier = AutoModelForImageClassification.from_pretrained(checkpoint)
    classifier.base_model.save_pretrained(backbone_only)
    AutoImageProcessor.from_pretrained(checkpoint).save_pretrained(backbone_only)

    with pytest.raises(ValueError, match="missing native classifier-head parameters.*classifier.weight"):
        load_adapter(backbone_only, training_args=training_args())


@pytest.mark.parametrize(
    ("params", "selected_suffixes"),
    [
        (None, None),
        ((r"re:vit\.encoder\.layer\.[01]\.output\.dense\.(weight|bias)",), ("output.dense.weight", "output.dense.bias")),
        (("vit.encoder.layer.*.output.dense.weight",), ("output.dense.weight", "attention.output.dense.weight")),
    ],
    ids=("all-backbone", "regex", "legacy-wildcard"),
)
def test_classifier_default_and_pattern_scopes_exclude_the_head(tmp_path, manifest, params, selected_suffixes):
    checkpoint = write_vit_checkpoint(tmp_path / "two-layer-classifier", layers=2)
    trainer = VisionClassificationTrainer(
        str(checkpoint), data=manifest, config=CONFIG, args=training_args(params=params),
    )
    adapter = trainer.get_model()
    base = adapter.base_model
    if selected_suffixes is None:
        expected = {f"vit.{name}" for name, _ in base.base_model.named_parameters()}
    else:
        expected = {f"vit.encoder.layer.{layer}.{suffix}" for layer in (0, 1) for suffix in selected_suffixes}
    assert set(adapter.gradiend.param_map) == expected
    assert {name for name, parameter in base.named_parameters() if parameter.requires_grad} == expected
    assert not any(parameter.requires_grad for parameter in base.classifier.parameters())


def test_trained_head_is_used_by_the_trainer_and_reloaded_with_its_feature(manifest, tmp_path, monkeypatch):
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForImageClassification, ViTModel

    checkpoint = write_vit_checkpoint(tmp_path / "bare-vit", classifier=False)
    train = []
    for row in load_examples(manifest):
        if row.split == "train":
            train.append(row)
            Image.new("RGB", (16, 16), color="red" if row.label == "hat" else "blue").save(row.image)
        else:
            # These paths are valid manifest entries, but only the training images may be decoded.
            row.image.write_bytes(b"held-out data must not be opened during head training")

    args = training_args(experiment_dir=str(tmp_path / "run"), max_steps=1, do_eval=False)
    trainer = VisionClassificationTrainer(str(checkpoint), data=manifest, config=CONFIG, args=args)
    original_backbone = ViTModel.from_pretrained(checkpoint, add_pooling_layer=False)
    from_config = AutoModelForImageClassification.from_config
    initialized_heads = []

    def capture_initialized_head(*args, **kwargs):
        model = from_config(*args, **kwargs)
        initialized_heads.append({key: value.detach().clone() for key, value in model.classifier.state_dict().items()})
        return model

    with monkeypatch.context() as patch:
        patch.setattr(AutoModelForImageClassification, "from_config", capture_initialized_head)
        head_path = Path(trainer.train_classification_head(
            device="cpu", batch_size=len(train), num_train_epochs=10, learning_rate=0.05, seed=37,
        ))
    metadata = json.loads((head_path / "classification_head.json").read_text(encoding="utf-8"))
    assert metadata["schema_version"] == 1
    assert Path(metadata["base_model"]) == checkpoint.resolve()
    assert metadata["fit_split"] == "train"
    assert metadata["train_images"] == len(train)
    assert metadata["train_images_by_label"] == {"hat": 2, "no_hat": 2}
    [initial_head] = initialized_heads
    classifier = AutoModelForImageClassification.from_pretrained(head_path).eval()
    assert set(classifier.config.label2id) == {"hat", "no_hat"}
    assert classifier.config.label2id == metadata["label2id"]
    assert classifier.config.id2label == {index: label for label, index in classifier.config.label2id.items()}
    original_parameters = dict(original_backbone.named_parameters())
    fitted_parameters = dict(classifier.base_model.named_parameters())
    assert fitted_parameters.keys() == original_parameters.keys()
    for name, parameter in fitted_parameters.items():
        assert torch.equal(parameter, original_parameters[name])
    trained_head = {key: value.detach().clone() for key, value in classifier.classifier.state_dict().items()}
    assert any(not torch.equal(value, initial_head[key]) for key, value in trained_head.items())

    processor = AutoImageProcessor.from_pretrained(head_path)
    images = []
    for row in train:
        with Image.open(row.image) as image:
            images.append(image.copy())
    prepared = processor(images=images, return_tensors="pt")
    labels = torch.tensor([classifier.config.label2id[row.label] for row in train])
    with torch.no_grad():
        fitted_logits = classifier(**prepared).logits
        fitted_loss = F.cross_entropy(fitted_logits, labels)
        classifier.classifier.load_state_dict(initial_head)
        initial_loss = F.cross_entropy(classifier(**prepared).logits, labels)
    assert fitted_loss < initial_loss

    current = trainer.get_model()
    torch.testing.assert_close(current.score_image(train[0].image), fitted_logits[0])
    fresh = VisionClassificationTrainer(str(checkpoint), data=manifest, config=CONFIG, args=args)
    torch.testing.assert_close(fresh.get_model().score_image(train[0].image), fitted_logits[0])
    explicit_head = VisionClassificationTrainer(head_path, data=manifest, config=CONFIG, args=args)
    torch.testing.assert_close(explicit_head.get_model().score_image(train[0].image), fitted_logits[0])

    feature_path = tmp_path / "learned-with-head"
    trainer.train(output_dir=str(feature_path))
    reloaded = fresh.load_model(str(feature_path))
    assert reloaded.label2id == classifier.config.label2id
    assert Path(reloaded.base_model.name_or_path).resolve() == head_path.resolve()
    torch.testing.assert_close(reloaded.score_image(train[0].image), fitted_logits[0])
    explicit_feature = VisionClassificationTrainer(feature_path, data=manifest, config=CONFIG, args=args)
    torch.testing.assert_close(explicit_feature.get_model().score_image(train[0].image), fitted_logits[0])


def test_classification_head_reuse_checks_training_split_and_contents(checkpoint, manifest, tmp_path):
    args = training_args(experiment_dir=str(tmp_path / "run"))
    trainer = VisionClassificationTrainer(checkpoint, data=manifest, config=CONFIG, args=args)
    head_path = trainer.train_classification_head(device="cpu", num_train_epochs=1)
    rows = load_examples(manifest)

    next(row for row in rows if row.split == "test").image.write_bytes(b"new held-out content")
    reused = VisionClassificationTrainer(checkpoint, data=manifest, config=CONFIG, args=args)
    assert reused.train_classification_head(use_cache=True) == head_path

    training = next(row for row in rows if row.split == "train")
    changed = [replace(row, split="validation") if row.group_id == training.group_id else row for row in rows]
    with pytest.raises(ValueError, match="different training images or labels"):
        VisionClassificationTrainer(checkpoint, data=changed, config=CONFIG, args=args)

    alternate_args = training_args(experiment_dir=str(tmp_path / "other-run"))
    candidate = VisionClassificationTrainer(checkpoint, data=changed, config=CONFIG, args=alternate_args)
    with pytest.raises(ValueError, match="different training images or labels"):
        candidate.train_classification_head(output_path=head_path, use_cache=True)

    training.image.write_bytes(training.image.read_bytes() + b"changed training content")
    with pytest.raises(ValueError, match="different training images or labels"):
        VisionClassificationTrainer(checkpoint, data=manifest, config=CONFIG, args=args)


def test_encoder_uses_fixed_target_for_both_classes_in_validation(checkpoint, manifest):
    args = training_args()
    adapter = load_adapter(checkpoint, training_args=args)
    trainer = VisionClassificationTrainer(str(checkpoint), data=manifest, config=CONFIG, args=args)
    dataset = trainer.create_eval_data(adapter, split="validation")
    examples = [row for row in load_examples(manifest) if row.split == "validation"]

    assert len(dataset) == len(examples) == 4
    for index, row in enumerate(examples):
        fixed = adapter.with_label(adapter.prepare_image(row.image), "hat")
        assert dataset.training_data[index]["factual"]["labels"].item() == LABELS["hat"]
        torch.testing.assert_close(dataset[index]["source"], adapter(fixed))
        assert dataset[index]["label"] == (1 if row.label == "hat" else -1)


def test_encoder_cap_keeps_complete_pair_when_an_unpaired_target_comes_first(checkpoint, manifest, tmp_path):
    rows = load_examples(manifest)
    first_paired_target = next(row for row in rows if row.split == "validation" and row.label == "hat")
    unpaired_image = tmp_path / "unpaired-target.png"
    unpaired_image.write_bytes(first_paired_target.image.read_bytes())
    unpaired = replace(first_paired_target, image=unpaired_image, group_id=None, pair_id=None)
    trainer = VisionClassificationTrainer(str(checkpoint), data=(unpaired, *rows), config=CONFIG, args=training_args())

    result = trainer.evaluate_encoder(split="validation", max_size=2, return_df=True, device="cpu")

    assert result["fixed_label"]["n_images"] == 2
    assert result["fixed_label"]["n_pairs"] == 1
    assert set(result["encoder_df"]["source_id"]) == {"hat", "no_hat"}
    assert result["encoder_df"]["pair_id"].tolist() == [first_paired_target.pair_id] * 2


def test_tiny_checkpoint_trains_and_runs_fixed_and_true_label_encoder_eval(checkpoint, manifest, tmp_path):
    args = training_args(
        learning_rate=1e-3, max_steps=4, eval_steps=2, do_eval=True,
        selection_metric="roc_auc", convergent_metric="roc_auc",
    )
    trainer = VisionClassificationTrainer(str(checkpoint), data=manifest, config=CONFIG, args=args)

    assert trainer.train(output_dir=str(tmp_path / "learned")) is trainer
    assert trainer.get_training_stats()["training_stats"]["global_step"] == 4
    result = trainer.evaluate_encoder(split="validation", return_df=True, device="cpu")

    assert len(result["encoder_df"]) == 4
    for mode in ("fixed_label", "true_label"):
        metrics = result[mode]
        assert metrics["n_images"] == 4 and metrics["n_pairs"] == 2
        assert 0 <= metrics["roc_auc"] <= 1
        assert 0 <= metrics["roc_auc_by_rival"]["no_hat"] <= 1
        assert 0 <= metrics["paired_ranking_accuracy"] <= 1

    fresh = VisionClassificationTrainer(str(checkpoint), data=manifest, config=CONFIG, args=args)
    replay = fresh.evaluate_encoder(encoder_df=result["encoder_df"], split="validation", device="cpu")
    assert replay["fixed_label"] == result["fixed_label"]
    assert replay["true_label"] == result["true_label"]


def test_intervention_restores_base_and_feature_checkpoint_reloads(checkpoint, manifest, tmp_path):
    adapter = load_adapter(checkpoint, training_args=training_args())
    image = load_examples(manifest)[0].image
    with torch.no_grad():
        for parameter in adapter.gradiend.decoder.parameters():
            parameter.fill_(0.25)
    originals = {name: parameter.detach().clone() for name, parameter in adapter.base_model.named_parameters()}
    baseline = adapter.score_image(image)

    with pytest.raises(RuntimeError, match="forced failure"):
        with adapter.intervene(value=0.2, feature_factor=1.0):
            changed = {name for name, parameter in adapter.base_model.named_parameters() if not torch.equal(parameter, originals[name])}
            assert changed == {PARAMETER}
            raise RuntimeError("forced failure")
    for name, parameter in adapter.base_model.named_parameters():
        assert torch.equal(parameter, originals[name])
    torch.testing.assert_close(adapter.score_image(image), baseline)

    path = tmp_path / "feature"
    adapter.save_pretrained(path)
    reloaded = load_adapter(path)
    assert set(reloaded.gradiend.param_map) == {PARAMETER}
    torch.testing.assert_close(reloaded.score_image(image), baseline)
    example = load_examples(manifest)[0]
    torch.testing.assert_close(reloaded.create_gradients(example), adapter.create_gradients(example))


def test_decoder_uses_the_paired_effect_instead_of_a_constant_target_shift():
    labels = ["hat", "no_hat", "hat", "no_hat"]
    examples = [
        VisionClassificationExample(Path(f"{index}.png"), label, "validation", str(index // 2), str(index // 2))
        for index, label in enumerate(labels)
    ]
    margins = [1.0, -1.0, 0.5, -0.5]
    base = margin_metrics(examples, margins, "hat", ("no_hat",))
    shifted = margin_metrics(examples, [margin + 0.25 for margin in margins], "hat", ("no_hat",))
    better = margin_metrics(examples, [1.5, -1.25, 1.0, -0.75], "hat", ("no_hat",))
    assert base["margin_gap"] == pytest.approx(1.5)
    assert base["balanced_accuracy"] == base["both_images_correct"] == 1.0
    assert shifted["balanced_accuracy"] == base["balanced_accuracy"]
    assert shifted["margin_gap"] == pytest.approx(base["margin_gap"])
    assert shifted["target_mean_margin"] - base["target_mean_margin"] == pytest.approx(0.25)

    constant_edit = {**shifted, **score_shift(base, shifted), "weight_edit_l2": 0.1}
    improved_edit = {**better, **score_shift(base, better), "weight_edit_l2": 0.2}
    bad_accuracy = {**improved_edit, "margin_gap_delta": 9.0, "balanced_accuracy": 0.75}
    expensive_edit = {**improved_edit, "weight_edit_l2": 0.5}
    assert select_edit([constant_edit], base["balanced_accuracy"]) is None
    assert select_edit([expensive_edit, bad_accuracy, improved_edit, constant_edit], base["balanced_accuracy"]) is improved_edit


@pytest.mark.parametrize("shift", [-0.1, 0.1])
def test_float32_rounding_does_not_turn_constant_shift_into_an_improvement(shift):
    labels = ["hat", "no_hat", "hat", "no_hat"]
    examples = [
        VisionClassificationExample(Path(f"{index}.png"), label, "validation", str(index // 2), str(index // 2))
        for index, label in enumerate(labels)
    ]
    margins = torch.tensor([1.0, -0.8, 0.2, -0.5], dtype=torch.float32)
    base = margin_metrics(examples, margins, "hat", ("no_hat",))
    edited = margin_metrics(examples, margins + shift, "hat", ("no_hat",))
    assert edited["balanced_accuracy"] == base["balanced_accuracy"] == 1.0
    candidate = {**edited, **score_shift(base, edited), "weight_edit_l2": 0.1}
    assert candidate["margin_gap_delta"] == 0.0
    assert select_edit([candidate], base["balanced_accuracy"]) is None


def test_decoder_sweeps_validation_only_and_exports_selected_weights(checkpoint, manifest, tmp_path, monkeypatch):
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    args = training_args()
    adapter = load_adapter(checkpoint, training_args=args)
    trainer = VisionClassificationTrainer(str(checkpoint), data=manifest, config=CONFIG, args=args)
    monkeypatch.setattr(trainer, "get_model", lambda: adapter)
    with torch.no_grad():
        for parameter in adapter.gradiend.decoder.parameters():
            parameter.fill_(0.25)

    examples = load_examples(manifest)
    validation = next(row for row in examples if row.split == "validation")
    test = next(row for row in examples if row.split == "test")
    first_pixels = {row.split: adapter.prepare_image(row.image)["pixel_values"][0] for row in (validation, test)}
    base_margins = torch.tensor([1.0, -1.0, 0.5, -0.5])
    calls = []

    def score_prepared(batch, *, base_model=None):
        [split] = [split for split, pixels in first_pixels.items() if torch.equal(pixels, batch["pixel_values"][0])]
        metadata = getattr(adapter, "active_intervention_metadata", None)
        fraction = None if metadata is None else metadata["value"]
        calls.append((split, fraction))
        if fraction is None:
            margins = base_margins
        elif fraction < 0:
            margins = base_margins + 0.25
        else:
            margins = torch.tensor([1.5, -1.25, 1.0, -0.75])
        logits = torch.zeros((len(margins), len(LABELS)))
        logits[:, LABELS["hat"]] = margins
        return logits

    monkeypatch.setattr(adapter, "score_prepared", score_prepared)
    result = trainer.evaluate_decoder(signed_fractions=(-0.1, 0.2), feature_factors=(1.0,))
    assert calls == [("validation", None), ("validation", -0.1), ("validation", 0.2), ("test", None), ("test", 0.2)]
    assert result["grid"][0]["margin_gap_delta"] == pytest.approx(0.0)
    assert result["selected"]["signed_fraction"] == 0.2
    assert result["test"]["edited"]["margin_gap_delta"] > 0

    output = tmp_path / "rewritten"
    originals = {name: parameter.detach().clone() for name, parameter in adapter.base_model.named_parameters()}
    update = trainer.decoder_update(0.2, 1.0).reshape_as(originals[PARAMETER])
    assert trainer.rewrite_base_model(result, output_dir=output) == str(output)
    exported = AutoModelForImageClassification.from_pretrained(output)
    for name, parameter in exported.named_parameters():
        expected = originals[name] + update if name == PARAMETER else originals[name]
        torch.testing.assert_close(parameter, expected)
    for name, parameter in adapter.base_model.named_parameters():
        assert torch.equal(parameter, originals[name])
    with Image.open(test.image) as image:
        rendered = AutoImageProcessor.from_pretrained(output)(images=image, return_tensors="pt")["pixel_values"]
    torch.testing.assert_close(rendered[0], first_pixels["test"])


def test_rewrite_refuses_source_classifier_and_feature_checkpoint_directories(checkpoint, manifest, tmp_path):
    args = training_args(max_steps=1, do_eval=False)
    trainer = VisionClassificationTrainer(str(checkpoint), data=manifest, config=CONFIG, args=args)
    feature_path = tmp_path / "learned"
    trainer.train(output_dir=str(feature_path))
    selection = {"selected": {"signed_fraction": 0.1, "feature_factor": 1.0}}

    for directory in (checkpoint, feature_path):
        files_before = {file: file.read_bytes() for file in directory.rglob("*") if file.is_file()}
        assert files_before
        with pytest.raises(ValueError, match="separate directory"):
            trainer.rewrite_base_model(selection, output_dir=directory)
        assert {file: file.read_bytes() for file in directory.rglob("*") if file.is_file()} == files_before


def test_evaluation_override_requires_same_native_class_order(checkpoint, manifest):
    from transformers import AutoModelForImageClassification

    trainer = VisionClassificationTrainer(str(checkpoint), data=manifest, config=CONFIG, args=training_args())
    override = AutoModelForImageClassification.from_pretrained(checkpoint)
    assert trainer.evaluate_base_model(override, split="test")["n_images"] == 4

    override.config.id2label = {0: "hat", 1: "other", 2: "no_hat"}
    override.config.label2id = {label: index for index, label in override.config.id2label.items()}
    assert override.classifier.out_features == len(LABELS)
    with pytest.raises(ValueError, match="native class order"):
        trainer.evaluate_base_model(override, split="test")


def test_encoder_detection_metrics_are_signed_and_allow_unpaired_images():
    labels = ["hat", "no_hat", "hat", "no_hat"]
    inversely_ranked = [-2.0, 2.0, -1.0, 1.0]
    result = encoding_metrics(labels, ["first", "first", "second", "second"], inversely_ranked, "hat", ("no_hat",))
    assert result["roc_auc"] == 0.0
    assert result["roc_auc_by_rival"] == {"no_hat": 0.0}
    assert result["paired_ranking_accuracy"] == 0.0
    unpaired = encoding_metrics(labels, [None] * 4, [0.0] * 4, "hat", ("no_hat",))
    assert unpaired["roc_auc"] == 0.5 and unpaired["paired_ranking_accuracy"] is None


def test_pipeline_pair_manifest_uses_native_labels_and_preserves_photo_pairs(tmp_path, photo_rows):
    from gradiend.examples.vision_classification_pipeline import pair_manifest

    source = tmp_path / "vlm-pairs.csv"
    fields = ("group_id", "split", "prompt", "image_a", "image_b", "answer_a", "answer_b")
    with source.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for hat, bare in zip(photo_rows[::2], photo_rows[1::2]):
            original = {
                "group_id": hat["group_id"], "split": hat["split"], "prompt": "Is it a hat?",
                "image_a": bare["image"], "image_b": hat["image"], "answer_a": "No", "answer_b": "Yes",
            }
            writer.writerow(original)
            writer.writerow({**original, "prompt": "A: hat or B: bare?", "answer_a": "B", "answer_b": "A"})
    converted = pair_manifest(source, tmp_path / "converted/classification.csv", "cap", "bare_head")
    examples = load_examples(converted)
    assert len(examples) == len(photo_rows)
    for index, (hat, bare) in enumerate(zip(examples[::2], examples[1::2])):
        assert hat.label == "cap" and hat.image == tmp_path / photo_rows[2 * index]["image"]
        assert bare.label == "bare_head" and bare.image == tmp_path / photo_rows[2 * index + 1]["image"]
        assert hat.pair_id == bare.pair_id and hat.group_id == bare.group_id and hat.split == bare.split


def test_pipeline_cpu_smoke_saves_metrics_when_no_edit_qualifies(checkpoint, manifest, tmp_path):
    # Identical inputs in each held-out pair force a zero gap for every edit.
    held_out = [row for row in load_examples(manifest) if row.split != "train"]
    for hat, bare in zip(held_out[::2], held_out[1::2]):
        bare.image.write_bytes(hat.image.read_bytes())
    output = tmp_path / "pipeline"
    result = subprocess.run(
        [
            sys.executable, "-m", "gradiend.examples.vision_classification_pipeline",
            "--data", str(manifest), "--output", str(output), "--model", str(checkpoint),
            "--target", "hat", "--rival", "no_hat", "--device", "cpu",
            "--params", PARAMETER, "--topk", "8", "--smoke",
        ],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1"},
        capture_output=True, text=True, timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["smoke"] and metrics["mapped_dimensions"] == 8
    assert metrics["images_by_split"] == {"train": 4, "validation": 4, "test": 4}
    assert metrics["encoder"]["test"]["fixed_label"]["roc_auc"] == 0.5
    assert metrics["decoder"]["selected"] is None
    assert metrics["decoder"]["test"]["edited"] is None
    assert metrics["edited_classifier"] is None
    assert isinstance(metrics["convergence"], dict)
    assert (output / "classification_head/classification_head.json").is_file()
    assert (output / "encoder-validation.csv").is_file()
    assert (output / "encoder-test.csv").is_file()
    assert not (output / "edited-classifier").exists()
