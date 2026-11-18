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

# Print job setup details
echo "Job ID: ${PBS_JOBID}"
echo "Running on node: $(hostname)"
echo "Using Python: $(which python)"

# Execute training script
python gpu_aurora.py --epochs 3 --batch_size 64 --train 1000 --valid 1000
