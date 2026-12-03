# Image classification

`VisionClassificationTrainer` fits a classification head on a pretrained vision backbone and learns a feature from the classifier. Choose one target class and at least one rival. A GRADIEND training contrast holds a target image fixed and changes the class used to compute its loss. For hat detection, the two losses score the same photo against `hat` and `no_hat`.

## Run the complete example

From the repository checkout, install `pip install -e '.[vision]'` and run on a GPU workstation:

```bash
python -m gradiend.examples.vision_classification_pipeline --demo hat --output runs/hat-demo
```

The command fetches real Gros–Straub hat and bare-head pairs with subject-disjoint splits, fits a fresh classification head using training images, tunes and trains three GRADIEND seeds, evaluates the encoder and decoder, and saves a classifier rewrite when validation selects an edit. The default scope covers the full backbone with 5% prepruning. Downloading the demo requires `curl` 7.84 or newer on PATH and HTTPS access to Mendeley Data.

For a short run that downloads two pairs per subject, fits the head for one epoch, and takes two GRADIEND optimizer steps:

```bash
python -m gradiend.examples.vision_classification_pipeline --demo hat --smoke --output runs/hat-demo-smoke
```

For your own classification CSV or an existing paired manifest:

```bash
python -m gradiend.examples.vision_classification_pipeline --data images.csv --target hat --rival no_hat --output runs/my-feature
python -m gradiend.examples.vision_classification_pipeline --pairs pairs.json --target hat --rival no_hat --output runs/my-paired-feature
```

Choose a new output directory for each run. Outputs include `classification_head/`, GRADIEND checkpoints and training curves, per-image encoder CSV files, and `metrics.json` containing the validation grid, frozen selection, and test results. A qualifying edit also produces `edited-classifier/`. Smoke runs check execution with a limited training budget, and their convergence status is recorded.

Use `--params 'vit.encoder.layer.*'` for the encoder-block wildcard, `--topk` for a fraction or coordinate count, and `--model` and `--revision` for another compatible pretrained vision checkpoint. The built-in demo uses an alphabetical subject split and records the resulting split sizes. The historical pilot below uses its original frozen subject assignments.

## Prepare your own manifest

A CSV, pandas DataFrame, or sequence of example mappings can supply the dataset. Each row references one local image. The required fields are `image`, `label`, and `split`. A relative image path in a CSV resolves from the CSV's directory. Use `train`, `validation`, and `test` for split names. When you reuse a fitted classifier, labels must match the classifier's `id2label` or `label2id`, including capitalization.

Add `group_id` when several photos share a subject, object, or scene. Keep a group in one split. Use `pair_id` to link a target image to a matched rival image of the same subject or scene. Each pair needs two rows in the same split. Matched photographs let the evaluator measure whether the feature ranks the positive photo above the corresponding negative photo.

```csv
image,label,split,group_id,pair_id
photos/alex-cap.jpg,hat,train,alex,alex-01
photos/alex-bare.jpg,no_hat,train,alex,alex-01
photos/morgan-cap.jpg,hat,validation,morgan,morgan-01
photos/morgan-bare.jpg,no_hat,validation,morgan,morgan-01
photos/taylor-cap.jpg,hat,test,taylor,taylor-01
photos/taylor-bare.jpg,no_hat,test,taylor,taylor-01
```

For an actual run, collect enough images from multiple groups in each split. Include the target and each configured rival in training, validation, and test.

## Train and evaluate

Install the vision dependencies with `pip install -e '.[vision]'` from the repository checkout. The example starts with pretrained ViT and fits a head on the training split. The trainer then uses the fitted classifier to learn the GRADIEND feature.

```python
from gradiend import (
    PrePruneConfig,
    TrainingArguments,
    VisionClassificationConfig,
    VisionClassificationTrainer,
)

trainer = VisionClassificationTrainer(
    "google/vit-base-patch16-224",
    data="hat-photos.csv",
    config=VisionClassificationConfig(target_classes=("hat",), counterfactual_classes=("no_hat",)),
    args=TrainingArguments(
        source="both",
        target="diff",
        base_gradient_batch_size=1,
        gradiend_batch_size=8,
        pre_prune_config=PrePruneConfig(n_samples=128, topk=0.05, source="diff", batch_size=1),
        learning_rate="tune",
        convergent_metric="roc_auc",
        selection_metric="roc_auc",
        max_seeds=3,
        num_train_epochs=3,
        experiment_dir="runs/hat-feature",
    ),
)
trainer.train_classification_head()
trainer.train()

validation = trainer.evaluate_encoder(split="validation")
sign = -1 if validation["fixed_label"]["roc_auc"] < 0.5 else 1
test = trainer.evaluate_encoder(split="test")
auc = test["fixed_label"]["roc_auc"]
print("Held-out fixed-label AUROC", auc if sign == 1 else 1 - auc)

decoder = trainer.evaluate_decoder()
print("Held-out classifier margins", decoder["test"])
if decoder["selected"] is not None:
    trainer.rewrite_base_model(decoder, output_dir="runs/hat-feature/edited-classifier")
```

`train_classification_head()` fits only the head and saves the classifier and processor under `experiment_dir/classification_head`. Use `train_classification_head(use_cache=True)` to reuse that fitted head on a rerun. With a saved classifier that has the required native labels, pass its checkpoint path to the constructor and call `trainer.train()` directly.

`fixed_label` computes each image's gradient with the same target label. This is the main detection result. `true_label` uses the known label of each image and is a label-conditioned diagnostic. Both report signed AUROC and paired ranking accuracy when pairs are supplied. Choose the encoder sign on validation, then use that sign for test. Reversing the sign changes AUROC and paired ranking accuracy to `1 - score`, with ties worth half a correct rank.

`evaluate_decoder()` tests signed, norm-scaled weight updates. It selects a validation edit that improves the target–rival margin gap with at most a one-percentage-point loss in balanced accuracy. It evaluates the selected edit and baseline on test. When no edit qualifies, `selected` and the edited test result are `None`. `rewrite_base_model` saves the selected classifier and its processor for later inference.

## Choose which weights are eligible

Start with the default scope by leaving `signal_scope` unset. This makes all backbone parameters eligible for GRADIEND and keeps the classifier head fixed. With `topk=0.05`, pre-pruning ranks coordinates across the eligible parameters and keeps the top 5%, rounded up to a whole coordinate count. An integer `topk` specifies a count directly.

To limit a ViT run to its encoder blocks, pass this scope as `signal_scope` in `TrainingArguments`:

```python
from gradiend import SignalScope

scope = SignalScope.from_values(params=["vit.encoder.layer.*"])
```

The wildcard covers every parameter inside the ViT encoder blocks, including attention, feed-forward layers, and their normalization parameters. Use a regular expression only when you need a narrower pattern. For example, `r"re:vit\.encoder\.layer\.\d+\.output\.dense\.(weight|bias)"` selects just the feed-forward output projections.

## Reproduce the matched-photo hat pilot

The pilot uses the 11 subjects in the Gros–Straub portrait dataset. The photographs span multiple head poses and lighting settings and are published under CC BY 4.0. [Dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC6321972/), [archive 1](https://data.mendeley.com/datasets/bpy24trj6s/1), [archive 2](https://data.mendeley.com/datasets/ycjd7mdsbs/1), [archive 3](https://data.mendeley.com/datasets/55wmmr8j3g/1), [archive 4](https://data.mendeley.com/datasets/zsv3bgp7t4/1).

The [pilot script](../../gradiend/examples/train_vision_classification_hat.py) expects the prepared Gros–Straub hat `matched.csv` with `group_id`, `split`, `head_pose`, `lighting_angle`, `capture_sequence_index`, `image_a`, `image_b`, `answer_a`, and `answer_b`. The source must contain 1,050 training pairs from six subjects, 350 validation pairs from two subjects, and 525 test pairs from three subjects. A is the `no hat` photo and B is the `hat` photo. Relative photo paths resolve from that manifest. For other photograph sets, use the own-data manifest and trainer above.

```bash
python -m gradiend.examples.train_vision_classification_hat prepare /path/to/matched.csv runs/hat
python -m gradiend.examples.train_vision_classification_hat fit runs/hat
```

`prepare` preserves the original pilot's head-fitting recipe and provenance. It verifies the pairs, trains a binary linear head on frozen ViT CLS features from the training split, and saves the checkpoint, processor, `classification.csv`, and `head_fit.json`. The original pilot budget used the final ViT feed-forward output projection and kept 118,004 of its 2,360,064 coordinates. These are the `fit` defaults. The script saves the learning-rate search, full seed histories, per-image encoder scores, and `feature/metrics.json`. The decoder test results include a shuffled update with the same L2 norm and mapped coordinates as the validation-selected edit.

To compare the original projection with all 12 encoder blocks at the same coordinate budget, reuse the prepared classifier and choose a separate output directory.

```bash
python -m gradiend.examples.train_vision_classification_hat fit runs/hat \
  --params 'vit.encoder.layer.*' \
  --topk 118004 --output runs/hat-wide
```
