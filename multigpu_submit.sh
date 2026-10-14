#!/bin/bash -l
#PBS -N pytorch_simple_test
#PBS -l select=1:ngpus=4 
#PBS -l walltime=00:10:00
#PBS -q debug
#PBS -A PIGAN
#PBS -l filesystems=home:eagle
#PBS -j oe

# Change directory to where the job was submitted from
cd ${PBS_O_WORKDIR}

# Load standard ALCF PyTorch module/Conda environment
module use /soft/modulefiles
module load conda
conda activate

# number of gpus per node on polaris
N_GPUS=4

# Print job setup details
echo "Job ID: ${PBS_JOBID}"
echo "Running on node: $(hostname)"
echo "Using Python: $(which python)"

# Execute training script using torchrun for multi-gpu
torchrun --nproc_per_node=${N_GPUS} multigpu_train.py
