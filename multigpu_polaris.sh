#!/bin/bash -l
#PBS -N multigpu_polaris
#PBS -l select=1:ngpus=4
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

# number of gpus per node on polaris
N_GPUS=4

# Print job setup details
echo "Job ID: ${PBS_JOBID}"
echo "Running on node: $(hostname)"
echo "Using Python: $(which python)"

# execute training script using torchrun for multi-gpu
# we need baseline_t1 and baseline_t1_same_epochs from single gpu
torchrun --numa-binding node --nproc_per_node=${N_GPUS} multigpu_polaris.py \
--epochs 1 --baseline_t1 210 --baseline_t1_same_epochs 210 --batch_size 64  \
--train 7500 --valid 2500
