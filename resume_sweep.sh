#!/usr/bin/env bash
# Idempotent resume for the 20-seed parallel sweep.
# Relaunches ONLY seeds whose atomic pkl is missing. Safe to run repeatedly.
# Recovery tool: run this only AFTER the live fleet has died (it refuses if
# workers are still alive, to avoid double-running a seed).
set -euo pipefail
cd /tmp/mmm-loop

# Guard: never run alongside a live fleet.
if grep -lq sweep_worker /proc/[0-9]*/cmdline 2>/dev/null; then
  echo "REFUSING: sweep_worker processes are still alive. Kill the fleet first."
  exit 1
fi

mkdir -p /tmp/results/seeds
MISS=()
for s in $(seq 0 19); do
  [ -f "/tmp/results/seeds/seed_${s}.pkl" ] || MISS+=("$s")
done

if [ ${#MISS[@]} -eq 0 ]; then
  echo "ALL 20 SEEDS PRESENT — nothing to do."
  exit 0
fi

echo "Missing seeds (relaunching 4-wide): ${MISS[*]}"
printf '%s\n' "${MISS[@]}" | xargs -P 4 -I SEED \
  sh -c '.pixi/envs/default/bin/python sweep_worker.py "$1" > /tmp/results/seeds/log_"$1".txt 2>&1' _ SEED
echo "ALL_SWEEP_WORKERS_DONE $(date -u +%FT%TZ)" >> /tmp/results/sweep_fleet.log
echo "Resume complete."
