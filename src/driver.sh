#!/bin/bash
cd /workspaces/quantifying_the_null_zone__pre_20260630_161636_760aa0a6
source .venv/bin/activate
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
for i in 0 1 2; do
  echo "##### MODEL $i start $(date +%T)" >> logs/gen.log
  python -u src/run_gen.py $i >> logs/gen.log 2>&1
  echo "##### MODEL $i end $(date +%T)" >> logs/gen.log
done
echo "ALLDONE $(date +%T)" >> logs/gen.log
