"""Fit an image-classification head, learn GRADIEND, evaluate, and export."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from gradiend.examples.train_vision_classification_hat import _parse_topk


def pair_manifest(source, destination, target, rival):
    from gradiend.trainer.vision_language.data import load_matched_examples

    matches = load_matched_examples(source)
    rows = []
    seen = set()
    for pair in matches:
        key = (pair.positive.image, pair.negative.image, pair.group_id, pair.split)
        if key in seen:
            continue
        seen.add(key)
        index = len(seen) - 1
        for example, label in ((pair.positive, target), (pair.negative, rival)):
            rows.append({
                "image": str(example.image), "label": label, "split": pair.split,
                "group_id": pair.group_id, "pair_id": str(index),
            })
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return destination


def run(args):
    import torch
    from gradiend import (
        PrePruneConfig, SignalScope, TrainingArguments,
        VisionClassificationConfig, VisionClassificationTrainer,
    )
    from gradiend.trainer.vision.classification.data import load_examples

    torch.set_num_threads(2)
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    target = args.target or "hat"
    rivals = args.rival or ["no_hat"]
    source = args.data
    if args.demo:
        from gradiend.examples.vlm_prepare_gros_straub import prepare_gros_straub
        source = prepare_gros_straub(
            output / "photos", concept=args.demo,
            max_pairs_per_subject=2 if args.smoke else None,
        )
    if args.pairs or args.demo:
        if len(rivals) != 1:
            raise ValueError("Paired input requires exactly one rival")
        source = pair_manifest(args.pairs or source, output / "data/classification.csv", target, rivals[0])
    rows = load_examples(source)
    training = TrainingArguments(
        experiment_dir=str(output), source="both", target="diff",
        signal_scope=None if args.params is None else SignalScope.from_values(params=args.params),
        base_gradient_batch_size=1, gradiend_batch_size=8,
        pre_prune_config=PrePruneConfig(
            n_samples=4 if args.smoke else 128, topk=args.topk, source="diff", batch_size=1, seed=0,
        ),
        learning_rate=1e-5 if args.smoke else "tune",
        max_seeds=1 if args.smoke else 3, min_convergent_seeds=None,
        saved_seed_runs="all_tried", convergent_metric="roc_auc", selection_metric="roc_auc",
        num_train_epochs=1 if args.smoke else 3, max_steps=2 if args.smoke else -1,
        eval_steps=1 if args.smoke else 48, encoder_eval_train_max_size=64,
    )
    trainer = VisionClassificationTrainer(
        args.model, data=source,
        config=VisionClassificationConfig(
            target_classes=(target,), counterfactual_classes=tuple(rivals), revision=args.revision,
        ),
        args=training,
    )
    print("Fitting classification head on training images", flush=True)
    trainer.train_classification_head(
        device=args.device, num_train_epochs=1 if args.smoke else 5,
    )
    trainer.to(args.device)
    print("Training GRADIEND", flush=True)
    trainer.train()
    encoder = {}
    sign = 1
    for split in ("validation", "test"):
        result = trainer.evaluate_encoder(split=split, return_df=True)
        if split == "validation":
            sign = -1 if result["fixed_label"]["roc_auc"] < 0.5 else 1
        result["encoder_df"].to_csv(output / f"encoder-{split}.csv", index=False)
        raw = result["fixed_label"]
        encoder[split] = {
            "fixed_label": raw, "true_label": result["true_label"],
            "validation_oriented_fixed_label_auroc": raw["roc_auc"] if sign == 1 else 1 - raw["roc_auc"],
        }
    print("Selecting decoder edit on validation and evaluating test", flush=True)
    decoder = trainer.evaluate_decoder()
    export = None
    if decoder["selected"] is not None:
        export = trainer.rewrite_base_model(decoder, output_dir=output / "edited-classifier")
    metrics = {
        "smoke": args.smoke, "model": args.model, "revision": args.revision,
        "images_by_split": dict(Counter(row.split for row in rows)),
        "scope": args.params, "pre_prune_topk": args.topk,
        "mapped_dimensions": trainer.get_model().gradiend.input_dim,
        "encoder_sign_from_validation": sign, "encoder": encoder, "decoder": decoder,
        "edited_classifier": export, "seed_report": trainer.get_seed_report(),
        "convergence": trainer.get_training_stats()["convergence_info"],
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    print(f"Saved results to {output / 'metrics.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--data", type=Path, help="Classification CSV with image, label and split")
    sources.add_argument("--pairs", type=Path, help="Existing VLM pairs.json or matched CSV")
    sources.add_argument("--demo", choices=("hat",), help="Download public matched hat photos")
    parser.add_argument("--output", type=Path, required=True, help="New directory for all outputs")
    parser.add_argument("--target")
    parser.add_argument("--rival", nargs="+")
    parser.add_argument("--model", default="google/vit-base-patch16-224")
    parser.add_argument("--revision")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--params", nargs="+", help="Optional parameter names, wildcards or re: expressions")
    parser.add_argument("--topk", type=_parse_topk, default=0.05)
    parser.add_argument("--smoke", action="store_true", help="One head epoch and two GRADIEND steps")
    args = parser.parse_args()
    if args.data and (not args.target or not args.rival):
        parser.error("--data requires --target and --rival")
    if args.revision is None and args.model == "google/vit-base-patch16-224":
        args.revision = "3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3"
    run(args)


if __name__ == "__main__":
    main()
