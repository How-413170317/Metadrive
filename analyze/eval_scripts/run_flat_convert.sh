#!/usr/bin/env bash
# Convert each block teacher to a flat-terrain student (teacher sees normal terrain, student sees height_scale 1).
cd "$(dirname "$0")/../.."
S=$(seq -s' ' 1 50)
run() {  # name map teacher
  echo "=== $1 start $(date)"
  .venv311/Scripts/python.exe distill.py --map "$2" --seeds $S --teacher default="$3" --init "$3" \
    --student-height-scale 1 --output "models/ppo_flat_$1.zip" > "logs/flat_$1.log" 2>&1
  echo "=== $1 exit $? $(date)"
}
run X  X  models_backup/ppo_distill_X_round3.zip
run SO SO models_backup/ppo_SO_teacher_distill2_round2.zip
run SC SC models_backup/ppo_SC_teacher_1154016.zip
run SR SR checkpoints/ppo_XSSORC_teacher2_continue_1182816_steps.zip
