#!/bin/bash
# run_ckpt_eval.sh PREFIX MODE : every checkpoint + final of PREFIX. MODE = 51-100 | 151-200 (XSSORC) | X (X map 51-100)
cd /c/Users/c0973/Desktop/Metadrive
PY=.venv311/Scripts/python.exe
for M in $(ls checkpoints/$1_continue_*_steps.zip | sort) models/$1.zip; do
  if [ "$2" = "X" ]; then
    MODEL=$M MAP=X SEEDS=51-100 CAPS=999 HEIGHT=1 BLOCK=X $PY analyze/eval_scripts/cap_eval.py 2>&1 | grep -E "CHK|Traceback"
  else
    MODEL=$M SEEDS=$2 HEIGHT=1 $PY analyze/eval_scripts/xssorc_eval.py 2>&1 | grep -E "CHK|Traceback"
  fi
done
echo DONE
