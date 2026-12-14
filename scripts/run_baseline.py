#!/usr/bin/env python3
"""Evaluate compact SST-2 classifiers on a fixed Yelp Polarity dev sample."""

from __future__ import annotations

import argparse
import json
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
import datasets
import sklearn
import transformers
from datasets import load_dataset
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
    brier_score_loss,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]


def json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=json_default) + "\n")


def load_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return config


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def select_stratified_sample(dataset, label_column: str, examples_per_class: int, seed: int):
    by_class: dict[int, list[int]] = {}
    for index, label in enumerate(dataset[label_column]):
        by_class.setdefault(int(label), []).append(index)

    expected_classes = {0, 1}
    if set(by_class) != expected_classes:
        raise ValueError(f"Expected binary class IDs {expected_classes}, found {set(by_class)}")

    rng = random.Random(seed)
    selected: list[int] = []
    for class_id in sorted(by_class):
        if len(by_class[class_id]) < examples_per_class:
            raise ValueError(
                f"Class {class_id} has {len(by_class[class_id])} examples; "
                f"need {examples_per_class}"
            )
        selected.extend(rng.sample(by_class[class_id], examples_per_class))
    rng.shuffle(selected)
    return dataset.select(selected), selected


def sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def snapshot_or_load(model_spec: dict[str, Any], weights_root: Path):
    key = model_spec["key"]
    checkpoint = model_spec["checkpoint"]
    revision = model_spec.get("revision", "main")
    snapshot_dir = weights_root / key
    manifest_path = snapshot_dir / "snapshot_manifest.json"

    if snapshot_dir.exists():
        if not manifest_path.exists():
            raise RuntimeError(
                f"{snapshot_dir} already exists without a manifest. Inspect it manually; "
                "the baseline script will not overwrite unverified weights."
            )
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("checkpoint") != checkpoint:
            raise RuntimeError(f"Snapshot at {snapshot_dir} belongs to another checkpoint")
        model = AutoModelForSequenceClassification.from_pretrained(snapshot_dir)
        tokenizer = AutoTokenizer.from_pretrained(snapshot_dir)
        if not manifest.get("parameter_count"):
            manifest["parameter_count"] = sum(
                parameter.numel() for parameter in model.parameters()
            )
            manifest["config"] = model.config.to_dict()
            write_json(manifest_path, manifest)
        return model, tokenizer, manifest, snapshot_dir

    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, revision=revision
    )
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=revision)
    resolved_revision = getattr(model.config, "_commit_hash", None)

    snapshot_dir.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(snapshot_dir, safe_serialization=True)
    tokenizer.save_pretrained(snapshot_dir)
    manifest = {
        "checkpoint": checkpoint,
        "requested_revision": revision,
        "resolved_revision": resolved_revision,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "config": model.config.to_dict(),
        "tokenizer_class": tokenizer.__class__.__name__,
    }
    write_json(manifest_path, manifest)
    return model, tokenizer, manifest, snapshot_dir


def evaluate_model(
    model_spec: dict[str, Any],
    config: dict[str, Any],
    sampled_dataset,
    original_indices: list[int],
    dataset_fingerprint: str,
    output_root: Path,
    weights_root: Path,
    device: torch.device,
) -> Path:
    model, tokenizer, snapshot_manifest, snapshot_dir = snapshot_or_load(
        model_spec, weights_root
    )
    model.to(device)
    model.eval()

    inference_config = config["inference"]
    data_config = config["data"]
    batch_size = int(inference_config["batch_size"])
    max_length = int(inference_config["max_length"])
    warmup_batches = int(inference_config["warmup_batches"])
    label_id_to_name = {
        int(label_id): str(label_name)
        for label_id, label_name in data_config["label_id_to_name"].items()
    }
    label_names = [label_id_to_name[label_id] for label_id in sorted(label_id_to_name)]
    if label_names != list(data_config["target_labels"]):
        raise ValueError("target_labels and label_id_to_name disagree in the YAML")
    output_label_names = list(model_spec["expected_output_labels"])
    if len(output_label_names) != int(model.config.num_labels):
        raise ValueError(
            f"{model_spec['key']} config has {model.config.num_labels} labels but YAML "
            f"lists {len(output_label_names)}. Audit the checkpoint before evaluation."
        )
    if output_label_names != label_names:
        raise ValueError(
            "This baseline expects source and target class order to match. "
            f"Source={output_label_names}, target={label_names}"
        )

    texts = list(sampled_dataset[data_config["text_column"]])
    gold = np.asarray(sampled_dataset[data_config["label_column"]], dtype=np.int64)
    if set(np.unique(gold).tolist()) != {0, 1}:
        raise ValueError(f"Unexpected target label IDs: {np.unique(gold).tolist()}")

    batches = [
        (start, min(start + batch_size, len(texts)))
        for start in range(0, len(texts), batch_size)
    ]

    def encode_batch(start: int, end: int):
        return tokenizer(
            texts[start:end],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )

    # Warm up kernels and model execution; these calls are excluded from timing.
    with torch.inference_mode():
        for start, end in batches[:warmup_batches]:
            encoded = encode_batch(start, end)
            encoded = {name: tensor.to(device) for name, tensor in encoded.items()}
            _ = model(**encoded).logits
        sync_if_cuda(device)

    run_predictions: list[int] = []
    run_logits: list[list[float]] = []
    run_probabilities: list[list[float]] = []
    run_sequences: list[int] = []
    batch_forward_ms: list[float] = []
    total_tokenize_ms = 0.0
    total_forward_ms = 0.0

    with torch.inference_mode():
        for start, end in batches:
            tokenize_start = time.perf_counter()
            encoded = encode_batch(start, end)
            total_tokenize_ms += (time.perf_counter() - tokenize_start) * 1000
            run_sequences.extend(encoded["attention_mask"].sum(dim=1).tolist())
            encoded = {name: tensor.to(device) for name, tensor in encoded.items()}

            sync_if_cuda(device)
            forward_start = time.perf_counter()
            logits = model(**encoded).logits
            sync_if_cuda(device)
            elapsed_ms = (time.perf_counter() - forward_start) * 1000
            total_forward_ms += elapsed_ms
            batch_forward_ms.append(elapsed_ms)

            probabilities = torch.softmax(logits, dim=-1)
            run_predictions.extend(probabilities.argmax(dim=-1).cpu().tolist())
            run_logits.extend(logits.float().cpu().tolist())
            run_probabilities.extend(probabilities.float().cpu().tolist())

    predictions = np.asarray(run_predictions, dtype=np.int64)
    precision, recall, f1, support = precision_recall_fscore_support(
        gold, predictions, labels=[0, 1], average=None, zero_division=0
    )
    confusion = confusion_matrix(gold, predictions, labels=[0, 1])
    total_examples = len(gold)
    wall_ms = total_tokenize_ms + total_forward_ms
    probability_array = np.asarray(run_probabilities, dtype=np.float64)
    probability_array /= probability_array.sum(axis=1, keepdims=True)
    confidence = probability_array.max(axis=1)
    correct = (predictions == gold).astype(np.float64)
    ece = 0.0
    bin_edges = np.linspace(0.0, 1.0, 16)
    for bin_index in range(len(bin_edges) - 1):
        lower, upper = bin_edges[bin_index], bin_edges[bin_index + 1]
        if bin_index == len(bin_edges) - 2:
            in_bin = (confidence >= lower) & (confidence <= upper)
        else:
            in_bin = (confidence >= lower) & (confidence < upper)
        if np.any(in_bin):
            ece += float(np.mean(in_bin)) * abs(
                float(np.mean(correct[in_bin])) - float(np.mean(confidence[in_bin]))
            )

    now = datetime.now(timezone.utc)
    run_id = f"{now.strftime('%Y%m%dT%H%M%SZ')}_{model_spec['key']}"
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    metrics = {
        "experiment_id": config["experiment"]["id"],
        "run_id": run_id,
        "model_key": model_spec["key"],
        "checkpoint": model_spec["checkpoint"],
        "checkpoint_revision": snapshot_manifest.get("resolved_revision"),
        "parameter_count": snapshot_manifest.get("parameter_count"),
        "snapshot_dir": str(snapshot_dir),
        "split_role": data_config["split_role"],
        "dataset_id": data_config["dataset_id"],
        "dataset_fingerprint": dataset_fingerprint,
        "sample_seed": config["experiment"]["seed"],
        "examples_per_class": data_config["examples_per_class"],
        "label_order": label_names,
        "count": total_examples,
        "metrics": {
            "accuracy": float(accuracy_score(gold, predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(gold, predictions)),
            "macro_precision": float(np.mean(precision)),
            "macro_recall": float(np.mean(recall)),
            "macro_f1": float(np.mean(f1)),
            "weighted_f1": float(
                precision_recall_fscore_support(
                    gold, predictions, average="weighted", zero_division=0
                )[2]
            ),
            "roc_auc_positive_class": float(roc_auc_score(gold, probability_array[:, 1])),
            "log_loss": float(log_loss(gold, probability_array, labels=[0, 1])),
            "brier_score_positive_class": float(
                brier_score_loss(gold, probability_array[:, 1])
            ),
            "expected_calibration_error_15_bins": ece,
            "per_class": {
                name: {
                    "precision": float(precision[index]),
                    "recall": float(recall[index]),
                    "f1": float(f1[index]),
                    "support": int(support[index]),
                }
                for index, name in enumerate(label_names)
            },
            "confusion_matrix_rows_true_columns_predicted": confusion.tolist(),
        },
        "timing": {
            "device": str(device),
            "batch_size": batch_size,
            "warmup_batches_excluded": min(warmup_batches, len(batches)),
            "tokenization_total_ms": total_tokenize_ms,
            "forward_total_ms": total_forward_ms,
            "tokenization_plus_forward_total_ms": wall_ms,
            "mean_forward_ms_per_batch": float(np.mean(batch_forward_ms)),
            "p50_forward_ms_per_batch": float(np.percentile(batch_forward_ms, 50)),
            "p95_forward_ms_per_batch": float(np.percentile(batch_forward_ms, 95)),
            "mean_tokenization_plus_forward_ms_per_example": wall_ms / total_examples,
            "examples_per_second": total_examples / (wall_ms / 1000),
            "timing_note": (
                "Forward time includes input transfer to device and synchronized model "
                "execution; tokenization is measured separately."
            ),
        },
        "sequence_lengths": {
            "max_length": max_length,
            "mean_nonpadding_tokens": float(np.mean(run_sequences)),
            "examples_at_max_length": int(sum(length >= max_length for length in run_sequences)),
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "transformers": transformers.__version__,
            "datasets": datasets.__version__,
            "scikit_learn": sklearn.__version__,
            "pyyaml": yaml.__version__,
            "device_name": (
                torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor()
            ),
        },
        "activation_capture": "not captured in baseline phase",
    }
    write_json(run_dir / "metrics.json", metrics)

    predictions_path = run_dir / "predictions.jsonl"
    errors_path = run_dir / "misclassified.jsonl"
    with predictions_path.open("w") as all_file, errors_path.open("w") as error_file:
        for local_index, dataset_index in enumerate(original_indices):
            probabilities = probability_array[local_index].tolist()
            record = {
                "dataset_id": data_config["dataset_id"],
                "source_split": data_config["source_split"],
                "dataset_index": int(dataset_index),
                "text": texts[local_index],
                "true_label_id": int(gold[local_index]),
                "true_label": label_names[int(gold[local_index])],
                "predicted_label_id": int(predictions[local_index]),
                "predicted_label": label_names[int(predictions[local_index])],
                "logits": run_logits[local_index],
                "probabilities": probabilities,
                "confidence": float(max(probabilities)),
                "nonpadding_tokens": int(run_sequences[local_index]),
                "at_max_length": bool(run_sequences[local_index] >= max_length),
            }
            serialized = json.dumps(record, ensure_ascii=False, default=json_default)
            all_file.write(serialized + "\n")
            if predictions[local_index] != gold[local_index]:
                error_file.write(serialized + "\n")

    write_json(
        run_dir / "run_manifest.json",
        {
            "config_path": "yamls/experiment_001_yelp_polarity.yaml",
            "model_key": model_spec["key"],
            "checkpoint": model_spec["checkpoint"],
            "checkpoint_revision": snapshot_manifest.get("resolved_revision"),
            "dataset_fingerprint": dataset_fingerprint,
            "selected_dataset_indices": original_indices,
            "created_at_utc": now.isoformat(),
        },
    )
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "yamls" / "experiment_001_yelp_polarity.yaml",
    )
    parser.add_argument("--model", help="Run one model key; default runs both separately")
    args = parser.parse_args()

    config = load_config(args.config)
    data_config = config["data"]
    seed = int(config["experiment"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    dataset = load_dataset(
        data_config["dataset_id"],
        split=data_config["source_split"],
        revision=data_config.get("revision"),
        cache_dir=str(ROOT / "data" / "hf_cache"),
    )
    label_feature = dataset.features[data_config["label_column"]]
    raw_label_names = getattr(label_feature, "names", None)
    expected_raw_labels = data_config.get("raw_label_names")
    if expected_raw_labels is not None and raw_label_names != expected_raw_labels:
        raise ValueError(
            f"Dataset raw labels changed: expected {expected_raw_labels}, "
            f"found {raw_label_names}"
        )
    sampled_dataset, indices = select_stratified_sample(
        dataset,
        data_config["label_column"],
        int(data_config["examples_per_class"]),
        seed,
    )
    dataset_fingerprint = getattr(dataset, "_fingerprint", "unknown")

    models = config["models"]
    if args.model:
        models = [model for model in models if model["key"] == args.model]
        if not models:
            raise ValueError(f"Unknown model key {args.model!r}")

    paths = config["paths"]
    weights_root = (ROOT / paths["unaltered_weights_dir"]).resolve()
    reports_root = (ROOT / paths["reports_dir"]).resolve() / "baselines"
    weights_root.mkdir(parents=True, exist_ok=True)
    reports_root.mkdir(parents=True, exist_ok=True)
    device = choose_device(config["inference"]["device"])

    for model_spec in models:
        run_dir = evaluate_model(
            model_spec,
            config,
            sampled_dataset,
            indices,
            dataset_fingerprint,
            reports_root,
            weights_root,
            device,
        )
        print(f"{model_spec['key']}: wrote {run_dir}")


if __name__ == "__main__":
    main()
