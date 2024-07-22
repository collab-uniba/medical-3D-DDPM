#!/bin/bash
#SBATCH -A IscrC_3D-DDPM
#SBATCH -p boost_usr_prod
#SBATCH --time 0-01:30:00
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:1
#SBATCH --mem=123000
#SBATCH --job-name=medical_3d_ddpm_training
#SBATCH --out=3d_ddpm_output_train.out
#SBATCH --err=3d_ddpm_errors.out

srun ./sample_exe