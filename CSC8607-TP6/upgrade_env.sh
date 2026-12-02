#!/bin/bash
#SBATCH --account=csc_8607
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=00:20:00
#SBATCH -J tp6-upgrade
#SBATCH -o logs/%x-%j.out

set -eo pipefail

source ~/miniforge3/etc/profile.d/conda.sh
conda activate deeplearning

echo "===== ENVIRONNEMENT ====="
hostname
which python
python --version

echo "===== INSTALLATION ====="

python -m pip install --upgrade --no-cache-dir \
    torch==2.14.1 \
    torchvision==0.29.1 \
    torchaudio==2.11.0 \
    --index-url https://download.pytorch.org/whl/cu126

echo "===== VERSIONS ====="

python -c "import torch; print('torch:', torch.__version__)"
python -c "import torchvision; print('torchvision:', torchvision.__version__)"
python -c "import torchaudio; print('torchaudio:', torchaudio.__version__)"
python -c "import torchao; print('torchao:', torchao.__version__)"

echo "===== VERIFICATION DES DEPENDANCES ====="

python -m pip check

echo "===== INSTALLATION TERMINEE ====="
