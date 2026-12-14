# Unaltered checkpoint snapshots

`scripts/run_baseline.py` saves each source checkpoint here on its first run,
before any editing. It records the resolved model revision, config, tokenizer
class, and parameter count in `snapshot_manifest.json`.

Treat these snapshots as immutable originals. Candidate edits belong in a
separate directory created by the later optimizer workflow. The baseline script
refuses to overwrite an existing snapshot.
