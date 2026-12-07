#!/bin/bash -l
#PBS -N multigpu_aurora
#PBS -l select=2
#PBS -l walltime=00:30:00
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
# map xpu's to seperate gpu's
export ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE

# suppress oneCCL non-error warnings
export CCL_LOG_LEVEL=error

# Print job setup details
echo "Job ID: ${PBS_JOBID}"
echo "Running on node: $(hostname)"
echo "Using Python: $(which python)"

# Total ranks = nodes * GPUs per node (e.g., 2 nodes * 2 tiles = 4)
WORLD_SIZE=4
PPN=2

# execute training using mpiexec for Intel XPU / oneCCL integration
# we need baseline_t1 and baseline_t1_same_epochs from single gpu
# using rank 8 to eliminate worker contention
mpiexec -n ${WORLD_SIZE} --ppn ${PPN} --cpu-bind depth -d 8 python multigpu_aurora.py \
--epochs 3 --baseline_t1 904 --baseline_t1_same_epochs 904 --batch_size 64 --train 7500 \
--valid 2500
