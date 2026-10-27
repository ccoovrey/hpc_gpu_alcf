# hpc_gpu_alcf
HPC GPU ALCF Project

To setup for polaris and sophia:
```bash
uv sync
source .venv/bin/activate
deactivate
```

To setup for aurora:
```bash
# single gpu
uv sync
source .venv/bin/activate
deactivate

# multi gpu
module load frameworks

python3 -m venv --system-site-packages .xpu_venv

source .xpu_venv/bin/activate
deactivate
```
