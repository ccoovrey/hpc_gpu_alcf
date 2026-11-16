#!/bin/bash -l
#PBS -N multigpu_aurora
#PBS -l select=2
#PBS -l walltime=00:10:00
#PBS -q debug
#PBS -A PIGAN
#PBS -l filesystems=home

# Change directory to where the job was submitted from
cd ${PBS_O_WORKDIR}

# Load standard ALCF environment
module load frameworks

# activate uv virtual environment
source .xpu_venv/bin/activate

# Extract the master node hostname from PBS_NODEFILE
export MASTER_ADDR=$(head -n 1 $PBS_NODEFILE)
export MASTER_PORT=29500

# suppress oneCCL non-error warnings
export CCL_LOG_LEVEL=error

# number of gpus per node on polaris
# this config is for 2 gpus
#N_GPUS=4

# Print job setup details
echo "Job ID: ${PBS_JOBID}"
echo "Running on node: $(hostname)"
echo "Using Python: $(which python)"

# Total ranks = nodes * GPUs per node (e.g., 2 nodes * 12 tiles = 24)
# going to make world_size = 4, ppn = 2
#WORLD_SIZE=24
#PPN=12
WORLD_SIZE=4
PPN=2

# execute training using mpiexec for Intel XPU / oneCCL integration
mpiexec -n ${WORLD_SIZE} --ppn ${PPN} python multigpu_aurora.py --epochs 1 --batch_size 64 --train 1000 --valid 1000
