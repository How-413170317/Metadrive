#!/bin/bash
# gen_eval_queue.sh TAG MODEL  -> n=3 616-620, n=4 711-715 (3 batches), n=5 sample of 27 maps 801-803
cd /c/Users/c0973/Desktop/Metadrive; set -o noclobber; PY=.venv311/Scripts/python.exe; TAG=$1; M=$2
run() { DRIVER=$M MAPS=$1 SEEDS=$2 CHECK=1 $PY analyze/eval_scripts/combo_eval.py > logs/geneval_${TAG}_$3.log 2>&1; }
M3=$(for a in X T O; do for b in X T O; do for c in X T O; do printf "%s%s%s," $a $b $c; done; done; done)
run ${M3%,} 616-620 n3
for a in X T O; do
  M4=$(for b in X T O; do for c in X T O; do for d in X T O; do printf "%s%s%s%s," $a $b $c $d; done; done; done)
  run ${M4%,} 711-715 n4_$a
done
run OOTXO,OOXOO,OOXXX,OTOTO,OTTOX,OTTXO,OTXTO,OTXTT,TOOTO,TOTTO,TOXXT,TTOTT,TTOTX,TTTOT,TTTTO,TXOOO,TXOTT,TXTOO,TXTXT,XOOTO,XOOXX,XOTTX,XOTXT,XOXXT,XTXOO,XXOOX,XXTXT 801-803 n5
echo "QUEUE $TAG DONE"
