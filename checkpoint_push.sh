#!/usr/bin/env bash
# Mirror all completed seed pickles + recovery artifacts to the off-box
# 'sweep-checkpoints' branch of pymc-labs/mmm-loop. Runs from an isolated
# dir (/tmp/ckpt) so the live sweep repo's working tree is never touched.
# Credentials are read from /tmp/ckpt/.gitcreds (created once at setup).
set -euo pipefail
CKPT=/tmp/ckpt
BR=sweep-checkpoints

if [ ! -f "$CKPT/.gitcreds" ]; then
  echo "ERROR: $CKPT/.gitcreds missing — run setup first."; exit 1
fi

mkdir -p "$CKPT/seeds"
cd "$CKPT"
if [ ! -d .git ]; then
  git init -q
  git remote add origin https://github.com/pymc-labs/mmm-loop.git
  git config user.email "daimon@pymc-labs.com"
  git config user.name "daimon-sweep"
  git config credential.helper "store --file=$CKPT/.gitcreds"
  git checkout -q --orphan "$BR"
fi

cp -f /tmp/results/seeds/seed_*.pkl        "$CKPT/seeds/"  2>/dev/null || true
cp -f /tmp/results/MANIFEST.md             "$CKPT/"        2>/dev/null || true
cp -f /tmp/mmm-loop/sweep_worker.py        "$CKPT/"        2>/dev/null || true
cp -f /tmp/mmm-loop/resume_sweep.sh        "$CKPT/"        2>/dev/null || true
cp -f /tmp/mmm-loop/checkpoint_push.sh     "$CKPT/"        2>/dev/null || true

N=$(ls "$CKPT"/seeds/seed_*.pkl 2>/dev/null | wc -l | tr -d ' ')
git add -A
if git commit -q -m "checkpoint: ${N}/20 seeds done @ $(date -u +%FT%TZ)"; then
  git push -q -f origin "$BR"
  echo "PUSHED ${N}/20 seeds to origin/${BR}"
else
  echo "no changes since last checkpoint (${N}/20 seeds)"
fi
