#!/usr/bin/env python3
"""Download pinned model snapshots and Yelp data without running evaluation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import yaml
from datasets import load_dataset
from huggingface_hub import HfApi, snapshot_download


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "yamls" / "experiment_001_yelp_polarity.yaml"


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def main() -> None:
    config = yaml.safe_load(CONFIG_PATH.read_text())
    weights_root = ROOT / config["paths"]["unaltered_weights_dir"]
    dataset_cache = ROOT / "data" / "hf_cache"
    weights_root.mkdir(parents=True, exist_ok=True)
    dataset_cache.mkdir(parents=True, exist_ok=True)
    hub_api = HfApi()
    model_records = []

    for model_spec in config["models"]:
        local_dir = weights_root / model_spec["key"]
        manifest_path = local_dir / "snapshot_manifest.json"
        if manifest_path.exists():
            existing = json.loads(manifest_path.read_text())
            if existing.get("checkpoint") != model_spec["checkpoint"]:
                raise RuntimeError(f"Refusing to replace unrelated snapshot at {local_dir}")
            print(f"Already downloaded: {model_spec['key']} ({local_dir})")
            model_records.append(existing)
            continue
        if local_dir.exists() and any(local_dir.iterdir()):
            raise RuntimeError(
                f"{local_dir} already contains files but has no snapshot manifest; "
                "inspect it before continuing."
            )

        revision = model_spec.get("revision", "main")
        info = hub_api.model_info(model_spec["checkpoint"], revision=revision)
        snapshot_download(
            repo_id=model_spec["checkpoint"],
            repo_type="model",
            revision=info.sha,
            local_dir=local_dir,
        )
        config_path = local_dir / "config.json"
        model_config = json.loads(config_path.read_text()) if config_path.exists() else {}
        record = {
            "checkpoint": model_spec["checkpoint"],
            "requested_revision": revision,
            "resolved_revision": info.sha,
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
            "parameter_count": None,
            "config": model_config,
            "download_method": "huggingface_hub.snapshot_download",
        }
        write_json(manifest_path, record)
        model_records.append(record)
        print(f"Downloaded {model_spec['key']} at {info.sha} to {local_dir}")

    data_config = config["data"]
    dataset = load_dataset(
        data_config["dataset_id"],
        revision=data_config.get("revision"),
        cache_dir=str(dataset_cache),
    )
    dataset_record = {
        "dataset_id": data_config["dataset_id"],
        "requested_revision": data_config.get("revision"),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "fingerprints": {
            split_name: split._fingerprint for split_name, split in dataset.items()
        },
        "rows_per_split": {split_name: len(split) for split_name, split in dataset.items()},
        "cache_dir": str(dataset_cache),
        "note": "The official test split is cached locally but is not used by baseline runs.",
    }
    data_record_path = ROOT / "data" / "assets_manifest.json"
    write_json(
        data_record_path,
        {
            "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
            "models": model_records,
            "dataset": dataset_record,
        },
    )
    print(f"Downloaded dataset splits: {dataset_record['rows_per_split']}")
    print(f"Asset manifest: {data_record_path}")


if __name__ == "__main__":
    main()
