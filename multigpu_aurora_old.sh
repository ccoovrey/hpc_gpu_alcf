#!/bin/bash -l
#PBS -N pytorch_simple_test
#PBS -l select=1
#PBS -l walltime=00:10:00
#PBS -q debug
#PBS -A PIGAN
#PBS -l filesystems=home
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

# execute training using mpiexec for Intel XPU / oneCCL integration
mpiexec -n ${N_GPUS} --ppn ${N_GPUS} python multigpu_aurora.py--epochs 1 --batch_size 64 --train 1000 --valid 1000
