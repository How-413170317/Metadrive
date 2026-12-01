#!/bin/bash
# Usage: run_idm_eval.sh MAP   -> evaluates every IDM-distill checkpoint on MAP, seeds 51-100, flat terrain
cd /c/Users/c0973/Desktop/Metadrive
PY=.venv311/Scripts/python.exe
for M in checkpoints/ppo_distill_XSSORC_idm_round1.zip checkpoints/ppo_distill_XSSORC_idm_round2.zip \
         checkpoints/ppo_distill_XSSORC_idm_round3.zip checkpoints/ppo_distill_XSSORC_idm_round4.zip \
         models/ppo_distill_XSSORC_idm.zip; do
  if [ "$1" = "XSSORC" ]; then B=O; else B=X; fi
  MODEL=$M MAP=$1 SEEDS=51-100 CAPS=999 HEIGHT=1 BLOCK=$B $PY analyze/eval_scripts/cap_eval.py 2>&1 | grep CHK
done
