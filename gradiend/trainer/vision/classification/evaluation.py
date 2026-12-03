"""Metrics for one-pole image classification."""

from collections import defaultdict
from math import isclose

import numpy as np

from gradiend.util.metrics import roc_auc_score


def _class_masks(labels, target, rivals):
    labels = np.asarray(labels)
    positive = labels == target
    negative = {rival: labels == rival for rival in rivals}
    if not positive.any() or not negative or any(not mask.any() for mask in negative.values()):
        raise ValueError("Evaluation needs images of the target and every configured rival class")
    if not np.all(positive | np.logical_or.reduce(list(negative.values()))):
        raise ValueError("Evaluation images must belong to the target or a configured rival class")
    return positive, negative


def _scores(values, count):
    scores = np.asarray(values, dtype=np.float64)
    if scores.shape != (count,) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per evaluation image")
    return scores


def _pair_indices(labels, pair_ids, target):
    pairs = defaultdict(dict)
    for index, (label, pair_id) in enumerate(zip(labels, pair_ids)):
        if pair_id is None:
            continue
        side = label == target
        if side in pairs[pair_id]:
            raise ValueError(f"Pair {pair_id!r} has multiple images on the same side")
        pairs[pair_id][side] = index
    for pair_id, sides in pairs.items():
        if len(sides) != 2:
            raise ValueError(f"Pair {pair_id!r} requires a target and a rival image")
    return [(sides[True], sides[False]) for sides in pairs.values()]


def encoding_metrics(labels, pair_ids, encoded, target, rivals):
    """Measure signed target-class detection, counting tied pairs as half correct."""
    scores = _scores(encoded, len(labels))
    positive, negatives = _class_masks(labels, target, rivals)
    pairs = _pair_indices(labels, pair_ids, target)
    pair_accuracy = None
    if pairs:
        target_indices, rival_indices = np.asarray(pairs).T
        differences = scores[target_indices] - scores[rival_indices]
        pair_accuracy = float(np.mean((differences > 0) + 0.5 * (differences == 0)))
    per_rival = {}
    for rival, mask in negatives.items():
        selected = positive | mask
        per_rival[rival] = float(roc_auc_score(positive[selected].tolist(), scores[selected].tolist()))
    return {
        "roc_auc": float(roc_auc_score(positive.tolist(), scores.tolist())),
        "roc_auc_by_rival": per_rival,
        "paired_ranking_accuracy": pair_accuracy,
        "n_pairs": len(pairs),
        "n_images": len(scores),
    }


def margin_metrics(examples, margins, target, rivals):
    """Summarize target-vs-rivals margins and the paired image effect."""
    labels = [example.label for example in examples]
    scores = _scores(margins, len(labels))
    positive, negatives = _class_masks(labels, target, rivals)
    pairs = _pair_indices(labels, [example.pair_id for example in examples], target)
    by_class = {name: float(scores[mask].mean()) for name, mask in negatives.items()}
    target_mean = float(scores[positive].mean())
    rival_mean = float(np.mean(list(by_class.values())))
    specificity = np.mean([np.mean(scores[mask] <= 0) for mask in negatives.values()])
    balanced_accuracy = float(0.5 * (np.mean(scores[positive] > 0) + specificity))
    margin_gap = target_mean - rival_mean
    both_images_correct = None
    if pairs:
        target_indices, rival_indices = np.asarray(pairs).T
        target_scores, rival_scores = scores[target_indices], scores[rival_indices]
        margin_gap = float(np.mean(target_scores - rival_scores))
        both_images_correct = float(np.mean((target_scores > 0) & (rival_scores <= 0)))
    return {
        "target_mean_margin": target_mean,
        "rival_mean_margin": rival_mean,
        "mean_margin_by_class": {target: target_mean, **by_class},
        "margin_gap": margin_gap,
        "balanced_accuracy": balanced_accuracy,
        "both_images_correct": both_images_correct,
        "n_pairs": len(pairs),
        "n_images": len(scores),
    }


def score_shift(baseline, edited):
    shifts = {
        f"{metric}_delta": edited[metric] - baseline[metric]
        for metric in ("margin_gap", "balanced_accuracy", "target_mean_margin", "rival_mean_margin")
    }
    # Logits reach the evaluator as float32. A common shift can round differently
    # on each image even when the underlying gap is unchanged.
    epsilon = np.finfo(np.float32).eps
    if isclose(edited["margin_gap"], baseline["margin_gap"], rel_tol=epsilon, abs_tol=epsilon):
        shifts["margin_gap_delta"] = 0.0
    return shifts


def select_edit(grid, baseline_balanced_accuracy):
    """Maximize the validation margin-gap gain under a one-point accuracy budget."""
    eligible = (
        row for row in grid
        if row["margin_gap_delta"] > 0
        and baseline_balanced_accuracy - row["balanced_accuracy"] <= 0.01 + 1e-12
    )
    return max(
        eligible,
        key=lambda row: (row["margin_gap_delta"], -row["weight_edit_l2"]),
        default=None,
    )
