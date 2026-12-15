#!/bin/bash
#SBATCH --job-name=Snake_SAC
#SBATCH --output=output_%j.txt
#SBATCH --partition=GPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit with sbatch}"
if [[ -f software/train.py ]]; then
    cd software
fi
if [[ ! -f train.py || ! -f ../hardware/description/snake_8.xml ]]; then
    echo "Submit from SlitheRLearning/ or software/ with the 8-module model present." >&2
    exit 1
fi

source "$HOME/.miniforge3/etc/profile.d/conda.sh"
conda activate slitherbot-sw

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

exec python -u train.py --n-envs "$SLURM_CPUS_PER_TASK" --device cuda "$@"
