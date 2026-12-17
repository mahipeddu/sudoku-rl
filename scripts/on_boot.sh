#!/usr/bin/env bash
# Run by cron at boot (@reboot): restarts the training chain after a power cut.
# The plan (EXTEND, END_AT) is in scripts/chain.env. After the deadline it does nothing.
# Remove with: crontab -l | grep -v sudoku-rl/scripts/on_boot.sh | crontab -
cd "$(dirname "$0")/.."
mkdir -p logs
exec >> logs/boot.log 2>&1
echo "[$(date '+%a %H:%M')] boot"
set -a; source scripts/chain.env; set +a
if [ "$(date +%s)" -ge $(( $(date -d "$END_AT" +%s) - 1800 )) ]; then
  echo "less than 30 min before the deadline ($END_AT): not restarting"; exit 0
fi
for i in $(seq 1 60); do nvidia-smi > /dev/null 2>&1 && break; sleep 10; done  # wait for the GPU driver
if ! nvidia-smi > /dev/null 2>&1; then echo "GPU driver not ready after 10 min: not restarting"; exit 1; fi
sleep 30  # let the rest of the system settle
echo "starting chain: EXTEND=$EXTEND END_AT=$END_AT"
exec bash scripts/overnight.sh
