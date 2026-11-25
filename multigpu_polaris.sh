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

# Extract the master node hostname from PBS_NODEFILE
#export MASTER_ADDR=$(head -n 1 $PBS_NODEFILE)
#export MASTER_PORT=29500

# number of gpus per node on polaris
# old cc
N_GPUS=4
#export NCCL_MULTI_RANK_GPU_ENABLE=1
#NNODES=$(wc -l < "$PBS_NODEFILE")
#NGPUS_PER_NODE=4
#NTOTRANKS=$((NNODES * NGPUS_PER_NODE))
#N_GPUS=4
# Total ranks = nodes * GPUs per node (e.g., 2 nodes * 2 tiles = 4)
#WORLD_SIZE=4
#export WORLD_SIZE=${NTOTRANKS}
#PPN=2

# Print job setup details
echo "Job ID: ${PBS_JOBID}"
echo "Running on node: $(hostname)"
echo "Using Python: $(which python)"

# Execute training script using torchrun for multi-gpu
# old cc
torchrun --numa-binding node --nproc_per_node=${N_GPUS} multigpu_polaris.py \
--epochs 1 --baseline_t1 210 --batch_size 64 --train 7500 --valid 2500
#mpiexec -n "${NTOTRANKS}" --ppn "${NGPUS_PER_NODE}" --cpu-bind depth -d 8 \
#python multigpu_polaris.py --epochs 1 --baseline_t1 210 --batch_size 64 \
#--train 7500 --valid 2500
#mpiexec -n "${NNODES}" --ppn 1 --cpu-bind depth -d 8 \
#torchrun --nnodes="${NNODES}" --nproc_per_node="${N_GPUS}" \
#multigpu_polaris.py --epochs 1 --baseline_t1 210 --batch_size 64 --train 7500 --valid 2500
#mpiexec -n ${WORLD_SIZE} --ppn ${PPN} --cpu-bind depth -d 8 python multigpu_polaris.py \
#--epochs 1 --baseline_t1 210 --batch_size 64 --train 7500 --valid 2500
