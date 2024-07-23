#!/bin/bash

#SBATCH -A IscrC_3D-DDPM
#SBATCH -p boost_usr_prod
#SBATCH --qos boost_qos_dbg
#SBATCH --time=00:30:00
#SBATCH --nodes 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:2
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --job-name=medical_3d_ddpm_training
#SBATCH --out=3d_ddpm_output_train.out
#SBATCH --err=3d_ddpm_errors.out

GPUS_PER_NODE=2
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=29500
export WORLD_SIZE=$(($GPUS_PER_NODE*$SLURM_NNODES))
echo "Master address: $MASTER_ADDR"
echo "Nodes:"
scontrol show hostnames $SLURM_JOB_NODELIST

SRUN_ARGS=" \
    --wait=60 \
    --kill-on-bad-exit=1 \
    "

srun $SRUN_ARGS train_multinode_exe $@
