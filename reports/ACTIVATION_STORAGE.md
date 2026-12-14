# Activation storage plan

## Recommendation

Do not write a tensor file for every prediction call. First preserve a fixed,
versioned **diagnostic bank** for each untouched model: a curated sample of
development examples containing errors and matched correct predictions from
both sentiment classes. Re-run this exact bank whenever an intervention is
compared. Keep the full baseline predictions and misclassified text in the
baseline report, but capture activations only for this bank.

This avoids storing repeated tensors for ordinary inference, makes model-to-
model comparisons repeatable, and keeps the larger activation artifacts
manageable. The optimizer should receive summaries and query results through
Python tools; it should not receive raw activation arrays serialized into its
prompt.

## What to capture first

For each selected example, save the final output of each Transformer block and
the embedding output (`output_hidden_states=True`). For a model with `L` blocks,
the saved stack has shape `(L + 1, T, H)` per example, where `T` is the padded
sequence length and `H` is the hidden width. Label index 0 as the embedding
output; indices 1 through `L` are block outputs.

Save token IDs, attention masks, logits, labels, predictions, confidence, and a
stable dataset row ID beside the activations. Use float16 for hidden states
after checking that summaries and interventions are unchanged within acceptable
tolerance; preserve logits in float32. Keep tokenizer, checkpoint revision,
config, sample IDs, sequence length, code revision, and capture date in a
manifest.

Do not capture attention matrices or Q/K/V tensors in the first pass. They add
storage and interpretation complexity. If the first analysis points to a
specific layer or behavior, add targeted forward hooks for that component in a
separate capture version. Feed-forward intermediate activations are a good
next target for neuron-level tests.

## File layout

Use sharded safetensors files, with one metadata JSONL row per example:

```text
reports/activations/<model_key>/<capture_id>/
├── manifest.json
├── examples.jsonl
├── shard-00000.safetensors
└── shard-00001.safetensors
```

Each shard can hold a fixed number of examples. Suggested tensor keys include
`hidden_states`, `input_ids`, `attention_mask`, `logits`, `labels`, and
`predictions`. The manifest records the row order for every shard. Never
overwrite a capture; use a new capture ID when model weights, code, sample, or
capture method changes.

## Sampling the diagnostic bank

Select examples only from the development split. Include misclassified examples
and correctly classified controls matched by true class and, where possible,
sequence length. Record the sampling rule and seed before inspecting outcomes.
Keep the official test split out of activation analysis and optimizer feedback
until the edit procedure is frozen.

## Storage estimate

For `N` examples, `L + 1` hidden-state tensors, padded length `T`, hidden width
`H`, and float16 storage, approximate hidden-state bytes are:

```text
N × (L + 1) × T × H × 2
```

For example, 500 examples with 5 saved states, `T=128`, and `H=256` take about
164 MB before metadata and file overhead. Measure actual files after the first
capture and adjust shard size or sample count if needed.
