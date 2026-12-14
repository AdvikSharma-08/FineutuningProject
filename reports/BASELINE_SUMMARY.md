# Initial Yelp Polarity development baseline

## Protocol

The two fixed M-FAC checkpoints were evaluated separately on the same
stratified sample: 1,000 negative and 1,000 positive reviews sampled from the
Yelp training split with seed `20261214`. The official Yelp test split was not
used. Runs used the RTX 3050 Laptop GPU, batch size 32, maximum sequence length
128, and five warm-up batches. Metrics and all predictions are in each linked
run directory.

| Model | Parameters | Accuracy | Macro F1 | Negative recall | Positive recall | ROC-AUC | Log loss | Mean end-to-end ms/example | Examples/sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BERT-Tiny SST-2 | 4,386,178 | 0.781 | 0.779 | 0.871 | 0.691 | 0.856 | 0.510 | 0.229 | 4,376 |
| BERT-Mini SST-2 | 11,171,074 | 0.799 | 0.797 | 0.906 | 0.692 | 0.895 | 0.488 | 0.514 | 1,944 |

- [Tiny run](baselines/20261214T150659Z_bert_tiny_sst2/metrics.json)
- [Mini run](baselines/20261214T150700Z_bert_mini_sst2/metrics.json)
- Both runs contain `predictions.jsonl` and `misclassified.jsonl`.

## Reading these numbers

This is an initial development result, not the final test estimate. The Mini
checkpoint is 1.8 percentage points more accurate on this sample and has higher
ROC-AUC, while taking about 2.25 times as much measured end-to-end time per
example. Both models have much lower positive than negative recall, which gives
the activation analysis a concrete error pattern to investigate.

The sample is balanced by construction, so its accuracy equals balanced
accuracy. Half of the examples reach the 128-token truncation limit; truncation
may affect the measured transfer gap. Keep this preprocessing fixed when
comparing an edited model, and report truncation as a limitation.
