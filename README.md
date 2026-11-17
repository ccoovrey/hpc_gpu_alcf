# hpc_gpu_alcf
HPC GPU ALCF Project

To setup for polaris and sophia:
```bash
uv sync
```
To activate for polaris and sophia:
```bash
source .venv/bin/activate
deactivate
```

To setup for aurora for single gpu:
```bash
# single gpu
uv sync
```
To activate for aurora single gpu:
```bash
source .venv/bin/activate
deactivate
```

To setup for aurora for multi-gpu:
```bash
# multi gpu
module load frameworks

python3 -m venv --system-site-packages .xpu_venv
```
To activate for aurora multi-gpu:
```bash
module load frameworks
source .xpu_venv/bin/activate
deactivate
```
