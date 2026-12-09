#!/bin/bash -l
#PBS -N singlegpu_polaris
#PBS -l select=1
#PBS -l walltime=00:20:00
#PBS -q debug
#PBS -A PIGAN
#PBS -l filesystems=eagle
#PBS -j oe

# Change directory to where the job was submitted from
cd ${PBS_O_WORKDIR}

# Load standard ALCF environment
module load frameworks

# activate uv virtual environment
source .venv/bin/activate

# Print job setup details
echo "Job ID: ${PBS_JOBID}"
echo "Running on node: $(hostname)"
echo "Using Python: $(which python)"

# Execute training script (baseline_t1 for epochs > 1)
python gpu_polaris.py --baseline_t1 17 --epochs 3 --batch_size 64 \
--train 7500 --valid 2500
