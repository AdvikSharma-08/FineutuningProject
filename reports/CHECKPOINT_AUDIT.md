# Checkpoint audit before baseline interpretation

Complete and save this audit for each pinned checkpoint revision before
interpreting its Yelp results.

## Downloaded checkpoint facts

| Model | Hub revision | Parameters | Layers | Hidden size | Heads | FFN width | Max positions | Vocabulary |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| M-FAC BERT-Tiny SST-2 | `41ad6709ec46b414749b37daf49cf5ca1c7dba7c` | 4,386,178 | 2 | 128 | 2 | 512 | 512 | 30,522 |
| M-FAC BERT-Mini SST-2 | `431f327124d470b035264800d0eaabcc667979e2` | 11,171,074 | 4 | 256 | 4 | 1,024 | 512 | 30,522 |

Both checkpoint cards document SST-2 fine-tuning. Their saved configs do not
include human-readable `id2label`/`label2id` entries. M-FAC's documented GLUE
SST-2 setup uses the standard order `0=negative`, `1=positive`; the YAML
records this mapping. Confirm the checkpoint output order against a labeled
source-task validation sample before making paper claims. The Yelp label
feature names are `"1"` and `"2"`; the dataset source defines class 1 as
negative and class 2 as positive, so encoded IDs 0 and 1 map to negative and
positive respectively. Full downloaded configs and revisions are in each model's
`unaltered_weights/<model_key>/snapshot_manifest.json`.

- [ ] Record immutable Hugging Face commit revision and model-card URL.
- [ ] Record `num_labels`, `id2label`, `label2id`, architecture, layer count,
  hidden size, attention heads, maximum positions, and exact parameter count.
- [ ] Confirm the checkpoint is a sentiment classifier fine-tuned on SST-2 and
  record its documented parent checkpoint and training procedure.
- [ ] Verify output index 0 means negative and index 1 means positive using
  config metadata and labeled SST-2 examples. Update
  `expected_output_labels` in the YAML if the order differs.
- [ ] Record tokenizer revision, vocabulary size, special tokens, and the
  actual tokenized lengths used by the baseline.
- [ ] Check whether the architecture accepts the configured `max_length`.
- [ ] Record model-card SST-2 metrics as references only; independently measure
  a held-out SST-2 sanity split if source-task behavior needs verification.

Do not evaluate Yelp predictions with a guessed label order. A label-order
mistake can invert predictions and invalidate all reported sentiment metrics.
