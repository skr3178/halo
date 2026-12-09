#!/usr/bin/env bash
# Local side of the Brev run: poll the VM log until "ALL DONE" (or the 15:20 IST deadline), then copy the rank
# results and logs back into ntl_pilot/runs/ and delete the instance. Prints progress lines as the log changes.
set -u
B=~/.local/bin/brev
R=/media/skr/storage/kaggle/halo/ntl_pilot/runs
end=$(date -d "15:20" +%s)
last=""
while [ "$(date +%s)" -lt "$end" ]; do
  log=$(timeout 120 $B exec ntl-h100 "cat ~/ntl/logs/brev_run.log" 2>/dev/null | grep -v "waiting for SSH" | grep -v "^ntl-h100$")
  if [ "$log" != "$last" ]; then echo "--- $(date +%H:%M:%S)"; echo "$log" | tail -4; last=$log; fi
  echo "$log" | grep -q "ALL DONE\|pull failed" && break
  sleep 120
done
mkdir -p "$R/rank" "$R/brev"
timeout 300 $B exec ntl-h100 "cd ~/ntl && tar czf ~/ntl_out.tgz rank logs \$(ls -d checkpoints/*/checkpoint-* 2>/dev/null | sed 's|\$|/adapter_config.json|')" >/dev/null 2>&1
timeout 300 $B copy ntl-h100:/home/ubuntu/ntl_out.tgz "$R/brev/ntl_out.tgz" && tar xzf "$R/brev/ntl_out.tgz" -C "$R/brev" \
  && cp -v "$R"/brev/rank/*.json "$R/rank/" 2>&1 | tail -5
timeout 180 $B delete ntl-h100 2>&1 | tail -2
echo "COLLECT DONE $(date +%H:%M:%S)"; timeout 60 $B ls 2>&1 | tail -2
