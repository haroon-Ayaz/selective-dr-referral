#!/usr/bin/env bash
# Runs on an already authorised pod. Never starts a pod, changes billing or terminates storage.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $(uname) == Linux && -n ${RUNPOD_POD_ID:-} ]] || { echo 'RunPod only'; exit 2; }
umask 077
export DR_ROOT=${DR_ROOT:-/workspace/dr2}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
: "${DR_DEADLINE:?Set the absolute Unix compute cutoff, leaving time for export and pod stop}"
mkdir -p "$DR_ROOT/logs" "$DR_ROOT/results"
read -ra models <<< "${MODELS:-retfound e2 dino effnet}"
read -ra ext <<< "${EXTERNAL:-}"
cores=$(nproc)
workers=${WORKERS:-$(( cores > 16 ? 12 : cores > 2 ? cores - 2 : 1 ))}
python scripts/monitor.py "$DR_ROOT/results/telemetry_${1:-idle}_$(date +%s).csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
run() {
    local left=$(( DR_DEADLINE - $(date +%s) ))
    ((left > 0)) || { echo 'Deadline reached'; return 124; }
    timeout -k 10s "${left}s" "$@"
}
dr() { run python -m dr2 "$@"; }
case "${1:-}" in
 bootstrap)
    if ! command -v 7z >/dev/null; then
        run apt-get update -qq
        run apt-get install -y -qq p7zip-full
    fi
    run python -m pip install --no-cache-dir -r requirements.txt
    if [[ " ${ext[*]} " =~ " aptos " || " ${ext[*]} " =~ " messidor " ]]; then
        run python -m pip install --no-cache-dir 'kaggle>=1.7.4,<3'
    fi
    run python -m unittest discover -v
    dr check "${models[@]}"
    ;;
 stage)
    dr check "${models[@]}"
    pids=()
    for job in paper1 mmrdr "${models[@]}"; do
        [[ $job == e2 ]] && continue
        dr fetch "$job" > "$DR_ROOT/logs/fetch-$job.log" 2>&1 &
        pids+=("$!")
    done
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    ((failed==0)) || { echo "See $DR_ROOT/logs/fetch-*.log"; exit 1; }
    dr prepare mmrdr --workers "$workers"
    dr verify "${models[@]}"
    ;;
 external)
    # This phase is safe to overlap with GPU training once MMRDR is prepared.
    [[ -f $DR_ROOT/manifests/mmrdr.csv ]] || exit 2
    failed=0
    for job in "${ext[@]}"; do
        if [[ ! -f $DR_ROOT/raw/$job/.staged ]]; then
            dr fetch "$job" || { failed=1; continue; }
        fi
        dr prepare "$job" --workers "$workers" || { failed=1; continue; }
        if [[ $job == idrid ]]; then dr prepare idrid_masks --workers 0 || failed=1; fi
    done
    exit "$failed"
    ;;
 pipeline)
    # Reserve CPU cores for decoding GPU minibatches while external downloads run.
    extra=$(( cores >= 8 ? cores / 3 : 1 ))
    main=$((workers>extra ? workers-extra : 1))
    WORKERS=$extra bash scripts/pod.sh external > "$DR_ROOT/logs/external.log" 2>&1 &
    extpid=$!
    failed=0
    WORKERS=$main bash scripts/pod.sh train || failed=1
    wait "$extpid" || failed=1
    if (( failed )); then
        echo 'Inspect the training output and external.log. Completed work is recoverable.'
        exit 1
    fi
    if (( ${#ext[@]} )); then bash scripts/pod.sh score; fi
    if [[ -f $DR_ROOT/runs/e2-probe-42/policies.json ]]; then dr compare; fi
    ;;
 train)
    for model in "${models[@]}"; do
        dr train "$model" --workers "$workers" --batch "${BATCH:-0}"
        dr score "$model" --workers "$workers" --batch "${BATCH:-0}"
    done
    ;;
 score)
    for model in "${models[@]}"; do
        dr score "$model" --workers "$workers" --batch "${BATCH:-0}" --cohorts mmrdr "${ext[@]}"
    done
    ;;
 xai)
    for model in "${models[@]}"; do dr xai "$model" --cohort "${MASKS:-idrid_masks}"; done
    ;;
 export)
    # Exclude raw images, external image paths, archive URLs, tokens and large optimiser state.
    python scripts/export.py
    ;;
 *) echo 'Use bootstrap, stage, pipeline, train, external, score, xai or export'; exit 2;;
esac
