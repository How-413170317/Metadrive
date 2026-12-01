#!/bin/bash
# run_repeat_eval.sh MODEL TAG : 3 repeats x XSSORC seeds 51-100 and 151-200 (flat), one line per run in logs/repeat_TAG.log
cd /c/Users/c0973/Desktop/Metadrive
PY=.venv311/Scripts/python.exe
for r in 1 2 3; do
  for S in 51-100 151-200; do
    MODEL=$1 SEEDS=$S HEIGHT=1 $PY analyze/eval_scripts/xssorc_eval.py 2>&1 | grep -E "CHK|Traceback" | sed "s/^/RUN$r /"
  done
done
echo DONE
