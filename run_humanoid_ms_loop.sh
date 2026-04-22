#!/bin/bash
# Auto-restart wrapper for multi-seed
for i in $(seq 1 30); do
  echo "=== MS Attempt $i at $(date) ===" >> run_log_humanoid_ms.txt
  python -u run_humanoid_ms.py
  EC=$?
  echo "=== MS Attempt $i exited $EC at $(date) ===" >> run_log_humanoid_ms.txt
  # Check if all 6 result files exist (3 seeds x 2 ranks)
  N=$(ls results/results_humanoid_ms_s*_r*.json 2>/dev/null | wc -l)
  if [ "$N" -ge 6 ]; then
    echo "=== All 6 result files exist, stopping ===" >> run_log_humanoid_ms.txt
    break
  fi
  sleep 5
done
