#!/bin/bash
# Auto-restart wrapper: if python dies, wait 5s and retry
for i in $(seq 1 20); do
  echo "=== Attempt $i at $(date) ===" >> run_log_humanoid.txt
  python -u run_humanoid.py
  EC=$?
  echo "=== Attempt $i exited $EC at $(date) ===" >> run_log_humanoid.txt
  # Check if final results file was produced
  if [ -f results/results_humanoid.json ]; then
    echo "=== Results file exists, stopping ===" >> run_log_humanoid.txt
    break
  fi
  sleep 5
done
