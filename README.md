# Compact sentiment transfer and weight-editing study

This workspace starts with a baseline transfer experiment: two compact
sentiment classifiers fine-tuned on SST-2 are evaluated on a fixed Yelp
Polarity development sample before any target-domain edits.

## Initial checkpoints

- `M-FAC/bert-tiny-finetuned-sst2`
- `M-FAC/bert-mini-finetuned-sst2`

Both model cards document SST-2 fine-tuning. The first run snapshots the
resolved checkpoint and tokenizer under `unaltered_weights/`. Treat those
snapshots as immutable originals. The model cards' label order, architecture,
and parameter counts must be checked before interpreting metrics; the YAML
records the currently expected negative/positive order.

## Initial evaluation

The first run samples 1,000 reviews from each Yelp Polarity class in the
training split using a fixed seed. This sample is the development set for
diagnosis and later edit selection. It writes a separate report for each model
under `reports/baselines/`, including accuracy, balanced accuracy, per-class
precision/recall/F1, confusion matrix, inference timing, all predictions, and
misclassified examples.

The official test split is reserved for final evaluation after the edit
procedure is frozen. The initial baseline does not capture activations; see
`reports/ACTIVATION_STORAGE.md` for the fixed-bank storage plan.

## Environment and command

Follow [SETUP.md](SETUP.md) to install the NVIDIA driver, create the PyTorch
environment, check GPU access, and download checkpoints and data. Then run:

```bash
python scripts/run_baseline.py
```

Run one checkpoint at a time with `--model bert_tiny_sst2` or
`--model bert_mini_sst2`. `scripts/download_assets.py` fetches model snapshots
and dataset splits before evaluation; its first run needs network access.

Before treating results as research evidence, record the exact resolved model
and dataset revisions and complete the checkpoint audit. See
`reports/CHECKPOINT_AUDIT.md`.
