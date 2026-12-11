#!/usr/bin/env bash
# Pod entrypoint: pull code + data from the HF dataset repo, train, push runs/<NAME> back, then delete this pod.
# Env: HF_TOKEN, REPO (hf dataset repo), NAME (run name), ARGS (extra train.py flags), MAX_HOURS (safety timeout, default 3)
# Sweep mode: RUNS="runA|--flag x;runB|--flag y;..." runs them PAR at a time on the one GPU (best.pt deleted to save upload), and
# uploads everything under results/$NAME/. Each run logs a FINAL line that this script echoes.
set -euo pipefail
cd /workspace
pip install -q huggingface_hub pronouncing numpy
python - <<PY
import os
from huggingface_hub import snapshot_download
snapshot_download(os.environ["REPO"], repo_type="dataset", local_dir="/workspace/hf", token=os.environ["HF_TOKEN"], allow_patterns=["code.tar.gz", "data/*"])
PY
mkdir -p mute-caveman/data/processed/vsr
tar xzf hf/code.tar.gz --no-same-owner -C mute-caveman
cp hf/data/* mute-caveman/data/processed/vsr/
cd mute-caveman
if [ -n "${RUNS:-}" ]; then
  export OMP_NUM_THREADS=$(( $(nproc) / ${PAR:-1} )); [ "$OMP_NUM_THREADS" -ge 1 ] || export OMP_NUM_THREADS=1
  run_one() {
    n="${1%%|*}"; args="${1#*|}"
    # container log gets: device line, every 10th epoch, FINAL (full output goes to the file)
    timeout "${RUN_TIMEOUT_MIN:-25}m" python training/model/train.py --name "$n" $args 2>&1 | tee "/workspace/$n.log" \
      | grep --line-buffered -E "^device|FINAL|^ep +[0-9]*0 " | sed -u "s/^/[$n] /" || true
    mkdir -p "runs/$n"; cp "/workspace/$n.log" "runs/$n/stdout.log"; rm -f "runs/$n/best.pt"
  }
  export -f run_one
  echo "$RUNS" | tr ';' '\n' | timeout "${MAX_HOURS:-3}h" xargs -P "${PAR:-1}" -I{} bash -c 'run_one "$1"' _ "{}" || echo "sweep exited non-zero"
  python - <<PY
import os
from huggingface_hub import HfApi
HfApi(token=os.environ["HF_TOKEN"]).upload_folder(folder_path="runs", path_in_repo=f"results/{os.environ['NAME']}", repo_id=os.environ["REPO"], repo_type="dataset")
PY
else
timeout "${MAX_HOURS:-3}h" python training/model/train.py --name "$NAME" ${ARGS:-} 2>&1 | tee "/workspace/$NAME.log" || echo "training exited non-zero"
mkdir -p "runs/$NAME" && cp "/workspace/$NAME.log" "runs/$NAME/stdout.log"
python - <<PY
import os
from huggingface_hub import HfApi
HfApi(token=os.environ["HF_TOKEN"]).upload_folder(folder_path=f"runs/{os.environ['NAME']}", path_in_repo=f"results/{os.environ['NAME']}", repo_id=os.environ["REPO"], repo_type="dataset")
PY
fi
echo "RESULTS UPLOADED"
# stop paying: delete this pod through the REST API (RUNPOD_API_KEY / RUNPOD_POD_ID are injected into every pod)
echo "self-delete: pod=${RUNPOD_POD_ID:-unset} api_key_len=${#RUNPOD_API_KEY}"
curl -s -o /dev/null -w "self-delete HTTP %{http_code}\n" -X DELETE "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID" -H "Authorization: Bearer $RUNPOD_API_KEY"
# curl exits 0 even on a 403, and a container that exits is RESTARTED by the platform (which re-ran the whole job); idle here until the agent deletes the pod
sleep infinity
