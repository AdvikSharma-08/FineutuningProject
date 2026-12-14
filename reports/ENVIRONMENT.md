# Environment record

Captured after environment setup on the host:

- OS: Ubuntu 24.04, kernel `7.0.0-43-generic`
- Python: 3.12.3 in `.venv`
- GPU: NVIDIA GeForce RTX 3050 Laptop GPU, 4 GiB advertised VRAM
- NVIDIA driver: 620.73.04
- PyTorch: 2.11.0+cu128; CUDA runtime 12.8; `torch.cuda.is_available()` true
- Transformers: 5.27.1
- Datasets: 5.2.0
- NumPy: 2.5.5
- scikit-learn: 1.10.0
- PyYAML: 6.0.4

Exact checkpoint revisions and Yelp dataset fingerprints are recorded in
`data/assets_manifest.json`. The installed environment is local to `.venv`.
The full resolved package list at setup time is in
`reports/environment-freeze.txt`. PyTorch was installed from
`https://download.pytorch.org/whl/cu128`.
