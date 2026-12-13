#!/bin/bash
#BSUB -q gpuv100
#BSUB -J "Transfer[1-10]"
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=4GB]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 02:00
#BSUB -o /zhome/36/d/168246/thesis/emulation-model-diffusion-process/init_problem/predictions/batch_outputs_DW_0841/flow4/transfer_%J_%I.out
#BSUB -e /zhome/36/d/168246/thesis/emulation-model-diffusion-process/init_problem/predictions/batch_outputs_DW_0841/flow4/transfer_%J_%I.err
#BSUB -u s214471@dtu.dk

set -euo pipefail
source "$HOME/2024-bifrost-dtu-project/environment/bin/activate"
cd /zhome/36/d/168246/thesis/emulation-model-diffusion-process/init_problem

# "Transfer[1-100]%4"
#BASE="/work3/s214471/thesis/MD_data/3D_double_well_adjusted_1e8steps_5e4burn_20261126_1008_trans1.npz"
#absolute path to fine tuning data and base checkpoint of model to be fine tuned.
DATA="/work3/s214471/thesis/MD_data/3D_double_well_wellD3_wellW1_wellA9p37_1e8steps_5e4burn_20261207_0841.npz"
#DATA="/work3/s214471/thesis/MD_data/3D_double_well_wellD6_wellW1_wellA5p2_1e8steps_5e4burn_20261207_0859.npz"
#DATA="/work3/s214471/thesis/MD_data/3D_double_well_wellD6_wellW1_wellA3_1e8steps_5e4burn_20261206_2323.npz"
#DATA="/work3/s214471/thesis/MD_data/3D_double_well_wellD3_wellW1_wellA3_1e8steps_5e4burn_20261206_2358.npz"

#BASE_CHECKPOINT="/work3/s214471/thesis/predictions/base/diffusion/100epochs_90000samples_freeze0_seedrandom_20261126_1333_checkpoint.pt"
#MODEL="diffusion" 
BASE_CHECKPOINT="/work3/s214471/thesis/predictions/base/flow/100epochs_90000samples_freeze0_seedrandom_20261126_1355_checkpoint.pt"
MODEL="flow4"  
RESUME_DIR="/work3/$USER/thesis/predictions/fine_tuning/DW_0841/$MODEL/"

#array job eftersrpøger 4 gpu'er
export OMP_NUM_THREADS=4
#begræns cpu tråde til det tal
export MKL_NUM_THREADS=4
# undgå ekstra tråde i OpenBLAS (måske problemer med parallelisering/ over-prallelisering))
export OPENBLAS_NUM_THREADS=1
#der er 450 jobs i alt, men vil gerne have 25 forskellige jobs kørende på samme tid, så sætter task-count til 25
# 150/10=15
# have to remember burnin of 50000 steps of the total 1e7 saved 1e8 steps.
python -m model.sweep \
  --mapping \
  --data "$DATA" \
  --base-checkpoint "$BASE_CHECKPOINT" \
  --resume-dir "$RESUME_DIR" \
  --task-count 10 \
  --sample-points 10 \
  --epoch-values 25 50 75 100 125 \
  --freeze-levels 0 1 2 \
  --repeats 1 \
  --task-index "$((LSB_JOBINDEX - 1))" \
  --save-checkpoints