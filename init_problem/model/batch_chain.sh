#!/bin/bash
#BSUB -q gpuv100
#BSUB -J "Transfer[1-15]"
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=4GB]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 03:30
#BSUB -o /zhome/36/d/168246/thesis/emulation-model-diffusion-process/init_problem/predictions/batch_outputs_chain1158/flow/transfer_%J_%I.out
#BSUB -e /zhome/36/d/168246/thesis/emulation-model-diffusion-process/init_problem/predictions/batch_outputs_chain1158/flow/transfer_%J_%I.err
#BSUB -u s214471@dtu.dk

set -euo pipefail
source "$HOME/2024-bifrost-dtu-project/environment/bin/activate"
cd /zhome/36/d/168246/thesis/emulation-model-diffusion-process/init_problem

# "Transfer[1-100]%4"
#absolute path to fine tuning data and base checkpoint of model to be fine tuned.
#DATA="/work3/s214471/thesis/MD_data/3D_double_well_adjusted_1e8steps_5e4burn_20261126_1008_trans1.npz"
DATA="/work3/s214471/thesis/MD_data/2D_chain_2cells_wellA3_1e8steps_5e4burn_20261126_1158.npz"
#2D_chain_2cells_wellA3_1e8steps_5e4burn_20261126_1145.npz


#BASE_CHECKPOINT="/work3/s214471/thesis/predictions/base/diffusion/100epochs_90000samples_freeze0_seedrandom_20261126_1333_checkpoint.pt"
#MODEL="diffusion"  
BASE_CHECKPOINT="/work3/s214471/thesis/predictions/base/flow/100epochs_90000samples_freeze0_seedrandom_20261126_1355_checkpoint.pt"
MODEL="flow"  
RESUME_DIR="/work3/$USER/thesis/predictions/fine_tuning/chain_1158/$MODEL/map_fine_20261208/"

#array job eftersrpøger 4 gpu'er
export OMP_NUM_THREADS=4
#begræns cpu tråde til det tal
export MKL_NUM_THREADS=4
# undgå ekstra tråde i OpenBLAS (måske problemer med parallelisering/ over-prallelisering))
export OPENBLAS_NUM_THREADS=1
#der er 150 jobs i alt, men vi vil gerne have 15 forskellige jobs kørende på samme tid, så vi sætter task-count til 15

python -m model.sweep \
  --mapping \
  --data "$DATA" \
  --base-checkpoint "$BASE_CHECKPOINT" \
  --resume-dir "$RESUME_DIR" \
  --task-count 15 \
  --sample-points 10 \
  --epoch-values 100 400 700 1000 1300 \
  --freeze-levels 0 1 2 \
  --repeats 1 \
  --task-index "$((LSB_JOBINDEX - 1))" \
  --save-checkpoints