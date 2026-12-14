# Reports and experiment artifacts

Each baseline invocation creates a separate run directory under
`reports/baselines/`, with metrics, all sampled predictions, misclassified
examples, and a run manifest. Models are evaluated separately using the same
fixed stratified Yelp development sample.

The official Yelp test split is reserved for final evaluation after any edit
selection procedure is frozen. See [ACTIVATION_STORAGE.md](ACTIVATION_STORAGE.md)
for the proposed activation capture format and sample policy. The host and
Python package setup is recorded in [ENVIRONMENT.md](ENVIRONMENT.md).
Initial results and caveats are summarized in [BASELINE_SUMMARY.md](BASELINE_SUMMARY.md);
dataset semantics are recorded in [DATASET_AUDIT.md](DATASET_AUDIT.md).
