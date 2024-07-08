#!/bin/bash
#SBATCH -A IscrC_3D-DDPM
#SBATCH -p boost_usr_prod
#SBATCH --time 0-01:30:00
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:2
#SBATCH --mem=246000
#SBATCH --job-name=medical_3d_ddpm_training
#SBATCH --out=3d_ddpm_output_train.out
#SBATCH --err=3d_ddpm_errors.out

srun ./train_exe
