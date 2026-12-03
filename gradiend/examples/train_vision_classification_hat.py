"""Fit a frozen-CLS hat classifier and learn a GRADIEND feature from paired photos."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
from itertools import product
import json
from pathlib import Path


_MODEL = "google/vit-base-patch16-224"
_REVISION = "3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3"
_LABELS = ("no_hat", "hat")
_SPLITS = {"train": (1050, 6), "validation": (350, 2), "test": (525, 3)}
_L2 = 0.01
_FIELDS = ("image", "label", "split", "group_id", "pair_id")
_CAPTURES = set(product(
    (f"pos_{index}" for index in range(5)),
    (f"angle_{index}" for index in range(1, 8)),
    (str(index) for index in range(5)),
))
_SCOPE = (r"re:vit\.encoder\.layer\.11\.output\.dense\.(weight|bias)",)
_TOPK = 0.05
_PRUNED_DIM = 118_004
_CONTROL_SEED = 0


def _prepared_rows(source: Path):
    source = source.resolve(strict=True)
    with source.open(encoding="utf-8-sig", newline="") as file:
        pairs = list(csv.DictReader(file))
    rows = []
    images, group_splits, captures = set(), {}, {}
    pair_counts = Counter()
    for pair in pairs:
        group, split = pair["group_id"], pair["split"]
        if not group or split not in _SPLITS or group_splits.setdefault(group, split) != split:
            raise ValueError(f"Unexpected split or identity leakage for {group!r}: {split!r}")
        capture = (pair["head_pose"], pair["lighting_angle"], pair["capture_sequence_index"])
        group_captures = captures.setdefault(group, set())
        pair_id = "/".join((group, *capture))
        if capture in group_captures or capture not in _CAPTURES:
            raise ValueError(f"Duplicate or unknown archive capture {pair_id!r}")
        if (pair["answer_a"], pair["answer_b"]) != ("no hat", "hat"):
            raise ValueError(f"Incorrectly labeled archive pair {pair_id!r}")
        group_captures.add(capture)
        pair_counts[split] += 1
        for key, label in zip(("image_a", "image_b"), _LABELS):
            image = (source.parent / pair[key]).resolve(strict=True)
            if not image.is_file() or image in images:
                raise ValueError(f"Missing or repeated archive image {image}")
            images.add(image)
            rows.append(dict(image=str(image), label=label, split=split, group_id=group, pair_id=pair_id))
    for group, group_captures in captures.items():
        if group_captures != _CAPTURES:
            raise ValueError(f"Archive subject {group!r} is missing {len(_CAPTURES - group_captures)} matched captures")
    subject_counts = Counter(group_splits.values())
    observed = {split: (pair_counts[split], subject_counts[split]) for split in _SPLITS}
    if observed != _SPLITS:
        raise ValueError(f"Unexpected subject or pair counts: {observed}. Expected {_SPLITS}.")
    return rows


def _write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def prepare(source, output, *, device, batch_size):
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, ViTForImageClassification

    rows = _prepared_rows(source)
    for row in rows:
        with Image.open(row["image"]) as image:
            image.verify()
    output.mkdir(parents=True, exist_ok=False)
    manifest = output / "classification.csv"
    with manifest.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {len(rows) // 2} image pairs. Reading frozen ViT training features.", flush=True)

    processor = AutoImageProcessor.from_pretrained(_MODEL, revision=_REVISION, use_fast=True)
    model = ViTForImageClassification.from_pretrained(_MODEL, revision=_REVISION, use_safetensors=True)
    model.to(device).eval().requires_grad_(False)
    torch.set_num_threads(2)
    train = [row for row in rows if row["split"] == "train"]
    feature_batches = []
    with torch.no_grad():
        for start in range(0, len(train), batch_size):
            images = []
            for row in train[start:start + batch_size]:
                with Image.open(row["image"]) as image:
                    images.append(image.convert("RGB"))
            inputs = processor(images=images, return_tensors="pt").to(device)
            cls = model.vit(**inputs).last_hidden_state[:, 0, :]
            if not bool(cls.isfinite().all()):
                raise ValueError(f"Non-finite CLS features at training image {start}")
            feature_batches.append(cls.cpu())
            if start % (16 * batch_size) == 0:
                print(f"CLS features {min(start + batch_size, len(train))}/{len(train)}", flush=True)

    features = torch.cat(feature_batches).double()
    targets = torch.tensor([_LABELS.index(row["label"]) for row in train])
    head = torch.nn.Linear(features.shape[1], len(_LABELS), dtype=torch.float64)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
    optimizer = torch.optim.LBFGS(head.parameters(), max_iter=100, line_search_fn="strong_wolfe")

    def objective():
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(head(features), targets) + _L2 * head.weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(objective)
    with torch.no_grad():
        logits = head(features)
        loss = torch.nn.functional.cross_entropy(logits, targets).item()
        accuracy = logits.argmax(dim=1).eq(targets).double().mean().item()
    if not bool(logits.isfinite().all()):
        raise ValueError("The fitted head returned non-finite logits")

    model.classifier = head.float().to(device).eval().requires_grad_(False)
    model.num_labels = len(_LABELS)
    model.config.id2label = dict(enumerate(_LABELS))
    model.config.label2id = {label: index for index, label in enumerate(_LABELS)}
    checkpoint = output / "vit-hat"
    model.save_pretrained(checkpoint)
    processor.save_pretrained(checkpoint)
    provenance = {
        "base_model": _MODEL,
        "revision": _REVISION,
        "source_manifest": str(source.resolve()),
        "source_manifest_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "classification_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "pairs_and_subjects_by_split": _SPLITS,
        "id2label": model.config.id2label,
        "fit_split": "train",
        "train_images": len(train),
        "objective": "mean cross entropy plus L2 penalty on the linear weight",
        "l2": _L2,
        "optimizer": "L-BFGS, 100 maximum iterations, zero initialization",
        "train_cross_entropy": loss,
        "train_accuracy": accuracy,
    }
    _write_json(output / "head_fit.json", provenance)
    print(json.dumps(provenance, indent=2, allow_nan=False), flush=True)


def _orient_metrics(metrics, sign):
    def orient(value):
        return value if sign == 1 or value is None else 1.0 - value

    return {
        **metrics,
        "roc_auc": orient(metrics["roc_auc"]),
        "roc_auc_by_rival": {name: orient(auc) for name, auc in metrics["roc_auc_by_rival"].items()},
        "paired_ranking_accuracy": orient(metrics["paired_ranking_accuracy"]),
    }


def _monitor_snapshot(training, step):
    history = training["training_stats"]
    return {
        "step": int(step),
        "roc_auc": history["roc_auc"][step],
        "correlation": history["scores"][step],
        "mean_by_class": history["mean_by_class"][step],
    }


def _parse_topk(value):
    try:
        count = int(value)
    except ValueError:
        try:
            fraction = float(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError("expected a positive integer or a fraction in (0, 1]") from exc
        if 0 < fraction <= 1:
            return fraction
    else:
        if count > 0:
            return count
    raise argparse.ArgumentTypeError("expected a positive integer or a fraction in (0, 1]")


def fit(pilot, *, device, params=_SCOPE, topk=_TOPK, output=None):
    import torch

    from gradiend import PrePruneConfig, SignalScope, TrainingArguments, VisionClassificationConfig, VisionClassificationTrainer

    pilot = pilot.resolve(strict=True)
    manifest = (pilot / "classification.csv").resolve(strict=True)
    checkpoint = (pilot / "vit-hat").resolve(strict=True)
    output = pilot / "feature" if output is None else output.resolve()
    provenance = json.loads((pilot / "head_fit.json").read_text(encoding="utf-8"))
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != provenance["classification_manifest_sha256"]:
        raise ValueError("The classification manifest changed after fitting the classifier head")
    args = TrainingArguments(
        experiment_dir=str(output),
        source="both", target="diff", signal_scope=SignalScope.from_values(params=params),
        base_gradient_batch_size=1, gradiend_batch_size=8, use_cached_gradients=False,
        pre_prune_config=PrePruneConfig(n_samples=128, topk=topk, source="diff", batch_size=1, seed=0),
        max_seeds=3, min_convergent_seeds=None, saved_seed_runs="all_tried",
        learning_rate="tune", convergent_metric="roc_auc", selection_metric="roc_auc",
        num_train_epochs=3, eval_steps=48, encoder_eval_train_max_size=64,
    )
    trainer = VisionClassificationTrainer(
        checkpoint, data=manifest,
        config=VisionClassificationConfig(target_classes=("hat",), counterfactual_classes=("no_hat",)),
        args=args,
    ).to(device)
    eligible_dimensions = trainer.get_model().gradiend.input_dim
    trainer.train()
    adapter = trainer.get_model()
    if tuple(params) == _SCOPE and topk == _TOPK and adapter.gradiend.input_dim != _PRUNED_DIM:
        raise ValueError(f"Expected {_PRUNED_DIM:,} mapped weights, got {adapter.gradiend.input_dim:,}")
    training = trainer.get_training_stats()
    seed_report = trainer.get_seed_report()
    if training is None or seed_report is None:
        raise RuntimeError("The pilot requires the selected training history and all seed results")
    selected_step = str(training["best_score_checkpoint"]["global_step"])
    final_step = max(training["training_stats"]["roc_auc"], key=int)
    monitor = {
        "initial": _monitor_snapshot(training, "0"),
        "selected": _monitor_snapshot(training, selected_step),
        "final": _monitor_snapshot(training, final_step),
        "convergence": training["convergence_info"],
    }
    print("Selected seed validation monitor", json.dumps(monitor, allow_nan=False), flush=True)

    encoder = {}
    sign = 1
    for split in ("validation", "test"):
        result = trainer.evaluate_encoder(split=split, source="factual", use_cache=False, return_df=True)
        if split == "validation" and result["fixed_label"]["roc_auc"] < 0.5:
            sign = -1
        frame = result["encoder_df"].assign(
            encoded_oriented=lambda rows: sign * rows["encoded"],
            encoded_true_label_oriented=lambda rows: sign * rows["encoded_true_label"],
        )
        frame.to_csv(output / f"encoder-{split}.csv", index=False)
        raw = {name: result[name] for name in ("fixed_label", "true_label")}
        encoder[split] = {"raw": raw, "oriented": {name: _orient_metrics(value, sign) for name, value in raw.items()}}
        print(f"{split.capitalize()} encoder", json.dumps(encoder[split], allow_nan=False), flush=True)

    decoder = trainer.evaluate_decoder()
    selected = decoder["selected"]
    if selected is not None:
        fraction, factor = selected["signed_fraction"], selected["feature_factor"]
        update = trainer.decoder_update(fraction, factor)
        permutation = torch.randperm(update.numel(), generator=torch.Generator().manual_seed(_CONTROL_SEED))
        shuffled = update.index_select(0, permutation.to(update.device))
        with adapter.intervene(value=fraction, signal="gradient", update_vector=shuffled):
            scores = trainer.evaluate_base_model(split="test")
        baseline = decoder["test"]["baseline"]
        decoder["test"]["shuffled"] = {
            **scores, "seed": _CONTROL_SEED, "weight_edit_l2": shuffled.norm().item(),
            **{f"{key}_delta": scores[key] - baseline[key] for key in (
                "margin_gap", "balanced_accuracy", "target_mean_margin", "rival_mean_margin",
            )},
        }
    print("Validation-selected decoder edit", json.dumps(selected, allow_nan=False), flush=True)
    print("Held-out decoder", json.dumps(decoder["test"], allow_nan=False), flush=True)
    _write_json(output / "metrics.json", {
        "head_fit": provenance,
        "eligible_dimensions": eligible_dimensions,
        "mapped_dimensions": adapter.gradiend.input_dim,
        "scope": params,
        "pre_prune_topk": topk,
        "learning_rate": training["training_args"]["learning_rate"],
        "seed_report": seed_report,
        "selected_seed_monitor": monitor,
        "encoder_sign_from_validation": sign,
        "encoder": encoder,
        "decoder": decoder,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    preparation = commands.add_parser("prepare", help="Validate archive pairs and fit the classifier head")
    preparation.add_argument("source", type=Path, help="The prepared Gros–Straub hat matched.csv")
    preparation.add_argument("output", type=Path)
    preparation.add_argument("--device", default="cuda")
    preparation.add_argument("--batch-size", type=int, default=16)
    training = commands.add_parser("fit", help="Train, tune and evaluate the hat feature")
    training.add_argument("pilot", type=Path, help="Output directory created by prepare")
    training.add_argument("--device", default="cuda")
    training.add_argument("--params", nargs="+", default=_SCOPE, help="Parameter names, wildcards, or re: patterns")
    training.add_argument("--topk", type=_parse_topk, default=_TOPK, help="Pre-prune fraction or coordinate count")
    training.add_argument("--output", type=Path, help="Feature experiment directory, defaults to PILOT/feature")
    args = parser.parse_args()
    if args.mode == "prepare":
        if args.batch_size < 1:
            parser.error("--batch-size must be positive")
        prepare(args.source, args.output, device=args.device, batch_size=args.batch_size)
    else:
        fit(args.pilot, device=args.device, params=args.params, topk=args.topk, output=args.output)


if __name__ == "__main__":
    main()
