#!/bin/bash
# eval_queue.sh TAG MODEL [xssorc]  -> n=3 606-615, n=4 706-710 (3 batches); optional XSSORC x4 + X
cd /c/Users/c0973/Desktop/Metadrive; set -o noclobber; PY=.venv311/Scripts/python.exe; TAG=$1; M=$2
if [ "$3" = xssorc ]; then
  bash analyze/eval_scripts/run_repeat2.sh $M 1 2 3 4 > logs/c3eval_${TAG}_xssorc.log 2>&1
  MODEL=$M MAP=X SEEDS=51-100 CAPS=999 HEIGHT=1 BLOCK=X $PY analyze/eval_scripts/cap_eval.py > logs/c3eval_${TAG}_X.log 2>&1
fi
M3=$(for a in X T O; do for b in X T O; do for c in X T O; do printf "%s%s%s," $a $b $c; done; done; done); M3=${M3%,}
DRIVER=$M MAPS=$M3 SEEDS=606-615 CHECK=1 $PY analyze/eval_scripts/combo_eval.py > logs/c3eval_${TAG}_n3.log 2>&1
for a in X T O; do
  M4=$(for b in X T O; do for c in X T O; do for d in X T O; do printf "%s%s%s%s," $a $b $c $d; done; done; done); M4=${M4%,}
  DRIVER=$M MAPS=$M4 SEEDS=706-710 CHECK=1 $PY analyze/eval_scripts/combo_eval.py > logs/c3eval_${TAG}_n4_$a.log 2>&1
done
echo "QUEUE $TAG DONE"
