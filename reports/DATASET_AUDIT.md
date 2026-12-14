# Yelp Polarity data audit

- Dataset: `fancyzhx/yelp_polarity`
- Resolved dataset fingerprint and split counts: `data/assets_manifest.json`
- Train split: 560,000 reviews
- Official test split: 38,000 reviews; reserved for final evaluation
- Fields: `text` and `label`
- Loaded label feature names: `"1"`, `"2"`
- Source semantics: source class 1 is negative; source class 2 is positive.
- Hugging Face integer encoding: ID 0 maps to source class 1/negative; ID 1
  maps to source class 2/positive.
- The initial development bank samples 1,000 examples per encoded label from
  the official training split using seed `20261214`.
- Tokenization uses the checkpoint tokenizer, truncation at 128 tokens, and
  dynamic padding within each batch. In the initial sample, 1,000 of 2,000
  examples reached the configured 128-token limit.

The class semantics are described in the [Yelp Polarity dataset source
card](https://huggingface.co/datasets/ajay232/yelp_polarity) and
[TensorFlow Datasets catalog](https://www.tensorflow.org/datasets/catalog/yelp_polarity_reviews).
