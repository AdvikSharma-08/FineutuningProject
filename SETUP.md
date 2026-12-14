# Environment, GPU, and experiment assets

This project uses **PyTorch**. The baseline and future activation capture are
written for PyTorch, and its CUDA-enabled wheel is straightforward to install
inside a project virtual environment. The host has an NVIDIA GeForce RTX 3050
Mobile and an AMD integrated GPU. Ubuntu's NVIDIA 620.73.04 driver is now
active; PyTorch 2.11.0+cu128 sees the GPU with 3.70 GiB available VRAM.

## 1. Install the Ubuntu NVIDIA driver

Use Ubuntu's driver tool, which selects a package compatible with the current
Ubuntu/kernel setup. Ubuntu currently reports `nvidia-driver-620-open` as the
recommended package for this GPU; check the recommendation again before
installing because repository recommendations can change.

```bash
ubuntu-drivers devices
sudo ubuntu-drivers install
sudo reboot
```

After reboot, check that `nvidia-smi` lists the RTX 3050 Mobile:

```bash
nvidia-smi
```

Ubuntu recommends its `ubuntu-drivers` or Additional Drivers app and warns that
installing drivers from other sources can conflict with its packages or Secure
Boot. See the [Ubuntu driver guide](https://ubuntu.com/desktop/docs/en/latest/how-to/graphics/install-nvidia-drivers/).

## 2. Create the project environment

The host currently has Python 3.12, which meets the current PyTorch Python
requirement. The `python3.12-venv` Ubuntu package is currently missing. Install
it first, then create the environment from the project root:

```bash
sudo apt install python3.12-venv
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install the CUDA-enabled PyTorch build used for this environment:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

This installed PyTorch `2.11.0+cu128`. For a future setup, check the official
selector for the current supported CUDA wheel; choose **Linux → Pip → Python →
CUDA**:

<https://pytorch.org/get-started/locally/>

Pick a CUDA option supported by the installed driver. PyTorch's prebuilt wheel
includes the CUDA runtime it needs; the host still needs a compatible NVIDIA
driver. A separate CUDA Toolkit installation is unnecessary for this
inference-only project. See the [PyTorch install guide](https://pytorch.org/get-started/locally/).

Then install the remaining project packages:

```bash
python -m pip install -r requirements.txt
```

We keep `torch` out of `requirements.txt` because its wheel command depends on
the chosen CUDA build. Record the exact PyTorch version and install command in
the run manifest or environment notes. The current environment's resolved
package list is captured in `reports/environment-freeze.txt`.

## 3. Check GPU access

```bash
python scripts/check_environment.py
```

Proceed with GPU timing only when both `nvidia-smi` and
`torch.cuda.is_available()` report the NVIDIA GPU. If CUDA remains unavailable,
use the output to diagnose the driver/PyTorch mismatch. CPU inference remains
possible, but CPU and GPU timing results must be reported separately.

## 4. Download model snapshots and dataset

After activating `.venv` and installing dependencies:

```bash
python scripts/download_assets.py
```

The script downloads the two configured SST-2 sentiment checkpoints into
`unaltered_weights/` at resolved Hub commit revisions. It downloads Yelp
Polarity into the Hugging Face cache under `data/hf_cache/` and records model
revisions, dataset fingerprints, and split sizes in
`data/assets_manifest.json`. The official test split is cached but the
baseline script only samples the configured development data from `train`.

The first download needs internet access. Disk use includes two model
checkpoints and the dataset cache; leave a few GB free for package wheels,
cache metadata, and later activation shards.

## 5. Run the first baseline

Complete `reports/CHECKPOINT_AUDIT.md` first, especially the model output label
order. Then run both models separately with:

```bash
python scripts/run_baseline.py
```

Or run one at a time:

```bash
python scripts/run_baseline.py --model bert_tiny_sst2
python scripts/run_baseline.py --model bert_mini_sst2
```

Reports are written under `reports/baselines/`. The run script snapshots the
weights before evaluation and refuses to overwrite existing snapshots.
