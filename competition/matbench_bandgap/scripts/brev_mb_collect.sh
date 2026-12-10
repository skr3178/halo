#!/usr/bin/env bash
# Local side of the Matbench Brev run: poll the VM log until "ALL DONE" (or the hard deadline), copy results back into
# matbench_probe/runs/brev_v3/, then DELETE the instance (so the credit stops).   usage: brev_mb_collect.sh DEADLINE
# DEADLINE as `date -d` understands it, e.g. "2026-12-10 01:30" (IST). Prints a line whenever the log changes.
# "TRAIN FAILED" does not stop the loop: the VM (models and images in place) stays up for a fix until the deadline.
set -u
B=~/.local/bin/brev
N=${N:-mb-mc}
R=/media/skr/storage/kaggle/halo/matbench_probe/runs/brev_v3
end=$(date -d "$1" +%s)
mkdir -p "$R"
last=""
while [ "$(date +%s)" -lt "$end" ]; do
  log=$(timeout 120 $B exec $N "cat ~/mb/logs/run.log" 2>/dev/null | grep -v "waiting for SSH" | grep -v "^$N$")
  if [ -n "$log" ] && [ "$log" != "$last" ]; then echo "--- $(date +%H:%M:%S)"; echo "$log" | tail -3; last=$log; fi
  echo "$log" > "$R/run_log_live.txt"
  echo "$log" | grep -q "ALL DONE\|pull failed" && break
  sleep 120
done
if ! echo "$last" | grep -q "ALL DONE"; then  # deadline or failure: pack whatever exists
  timeout 300 $B exec $N "cd ~/mb && tar czf ~/mb_out.tgz out logs data/*.manifest.json 2>/dev/null" >/dev/null 2>&1
fi
H=$(timeout 120 $B exec $N "echo \$HOME" 2>/dev/null | grep "^/" | tail -1); H=${H:-/home/ubuntu}
timeout 900 $B copy $N:$H/mb_out.tgz "$R/mb_out.tgz" && tar xzf "$R/mb_out.tgz" -C "$R" && echo "copied: $(du -sh "$R" | cut -f1)"
timeout 180 $B delete $N 2>&1 | tail -2
echo "COLLECT DONE $(date +%H:%M:%S)"; timeout 60 $B ls 2>&1 | tail -3
