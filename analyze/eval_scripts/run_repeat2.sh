#!/bin/bash
# run_repeat2.sh MODEL TAG RUNS... : extra repeats (RUN labels given), XSSORC 51-100 + 151-200
cd /c/Users/c0973/Desktop/Metadrive
PY=.venv311/Scripts/python.exe; M=$1; shift; for r in "$@"; do for S in 51-100 151-200; do
  MODEL=$M SEEDS=$S HEIGHT=1 $PY analyze/eval_scripts/xssorc_eval.py 2>&1 | grep -E "CHK|Traceback" | sed "s/^/RUN$r /"; done; done
