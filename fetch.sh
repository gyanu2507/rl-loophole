#!/bin/zsh
# Wait for a Kaggle kernel to stop, then download its output to out/<slug>.
slug=$1; dest=out/$slug; mkdir -p $dest
while true; do
  s=$(kaggle kernels status gyanumayank/$slug 2>/dev/null)
  case "$s" in *COMPLETE*|*ERROR*|*CANCEL*) break;; esac
  sleep 45
done
echo "$s"
kaggle kernels output gyanumayank/$slug -p $dest -o >/dev/null 2>&1
find $dest -name status.json -exec cat {} \;
