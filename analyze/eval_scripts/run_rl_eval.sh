#!/bin/bash
# run_rl_eval.sh XSSORC|X : evaluate every ppo_rl_XSSORC checkpoint + final, seeds 51-100, flat terrain
cd /c/Users/c0973/Desktop/Metadrive
PY=.venv311/Scripts/python.exe
for M in $(ls checkpoints/${PREFIX:-ppo_rl_XSSORC}_continue_*_steps.zip | sort) models/${PREFIX:-ppo_rl_XSSORC}.zip; do
  if [ "$1" = "XSSORC" ]; then
    MODEL=$M SEEDS=51-100 HEIGHT=1 $PY analyze/eval_scripts/xssorc_eval.py 2>&1 | grep -E "CHK|Traceback|Error"
  else
    MODEL=$M MAP=X SEEDS=51-100 CAPS=999 HEIGHT=1 BLOCK=X $PY analyze/eval_scripts/cap_eval.py 2>&1 | grep -E "CHK|Traceback|Error"
  fi
done
echo DONE
