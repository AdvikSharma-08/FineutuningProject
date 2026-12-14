# Dataset cache

`scripts/download_assets.py` stores the Hugging Face dataset cache under
`data/hf_cache/` and writes resolved split fingerprints and row counts to
`data/assets_manifest.json`. The official Yelp test split is downloaded for
later final evaluation, but baseline and optimizer development use only the
stratified development sample drawn from the training split.
