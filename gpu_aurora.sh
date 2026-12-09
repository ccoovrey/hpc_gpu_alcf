#!/bin/bash -l
#PBS -N singlexpu_aurora
#PBS -l select=1
#PBS -l walltime=00:20:00
#PBS -q debug
#PBS -A PIGAN
#PBS -l filesystems=flare
#PBS -j oe

# Change directory to where the job was submitted from
cd ${PBS_O_WORKDIR}

# Load standard ALCF environment
module load frameworks

# activate uv virtual environment
source .xpu_venv/bin/activate

# Force Intel oneAPI to target Level Zero GPUs
export ONEAPI_DEVICE_SELECTOR="level_zero:gpu"
export ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE

# Print job setup details
echo "Job ID: ${PBS_JOBID}"
echo "Running on node: $(hostname)"
echo "Using Python: $(which python)"

# Execute training script (baseline_t1 for epochs > 1)
python gpu_aurora.py --baseline_t1 34 --epochs 3 --batch_size 64 \
--train 7500 --valid 2500
