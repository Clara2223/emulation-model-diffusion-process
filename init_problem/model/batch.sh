#!/bin/bash
#BSUB -q gpuv100
#BSUB -J "Transfer[1-10]%4"
#BSUB -n 6
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 00:30
#BSUB -o predictions/batch_outputs/transfer_%J_%I.out
#BSUB -e predictions/batch_outputs/transfer_%J_%I.err

set -euo pipefail
source "$HOME/2024-bifrost-dtu-project/environment/bin/activate"
cd /zhome/36/d/168246/thesis/emulation-model-diffusion-process/init_problem

# "Transfer[1-100]%4"
#absolute path to fine tuning data and base checkpoint of model to be fine tuned.
DATA="/work3/s214471/thesis/MD_data/3D_double_well_adjusted_1e8steps_5e4burn_20261126_1008_trans1.npz"
BASE_CHECKPOINT="/work3/s214471/thesis/predictions/base/diffusion/100epochs_90000samples_freeze0_seedrandom_20261126_1333_checkpoint.pt"
MODEL="diffusion"  
RESUME_DIR="/work3/$USER/thesis/init_problem/predictions/finetuning/$MODEL/map_coarse_20261204"

#array job eftersrpøger 6 gpu'er
export OMP_NUM_THREADS=6
#begræns cpu tråde til det tal
export MKL_NUM_THREADS=6
# undgå ekstra tråde i OpenBLAS (måske problemer med parallelisering/ over-prallelisering))
export OPENBLAS_NUM_THREADS=1
#der er 60 jobs i alt, men vi vil gerne have 10 forskellige jobs kørende på samme tid, så vi sætter task-count til 10

python -m model.sweep \
  --mapping \
  --data "$DATA" \
  --base-checkpoint "$BASE_CHECKPOINT" \
  --resume-dir "$RESUME_DIR" \
  --task-count 10 \        
  --sample-points 5 \
  --epoch-values 25 50 75 100 \
  --freeze-levels 0 1 2 \
  --repeats 1 \
  --task-index "$((LSB_JOBINDEX - 1))" \
  --save-checkpoints