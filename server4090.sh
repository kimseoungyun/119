#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export BASE=${BASE:-"$HOME/119-private"}
[[ "$BASE" = /* ]] || { echo "BASE must be absolute"; exit 2; }
export HF_HUB_DISABLE_TELEMETRY=1
export PYTHONUNBUFFERED=1
py="$BASE/venv/bin/python"
prepared="$BASE/prepared"
cache="$BASE/features.pt"
run="$BASE/${RUN_NAME:-b0-b1}"
device=${DEVICE:-cuda}
case "$device" in cuda|cpu) ;; *) echo "DEVICE=cuda or cpu"; exit 2;; esac
action=${1:-help}
case "$action" in
  help|-h|--help)
    echo "setup -> download -> prepare (or prepare-record) -> check -> models -> extract -> train -> test (optional)"
    echo "BASE=$BASE   DEVICE=$device   run=$run"
    exit ;;
  setup)
    mkdir -p "$BASE"
    df -h "$BASE"
    build=cpu
    if [[ "$device" = cuda ]]; then
      nvidia-smi
      build=${CUDA_BUILD:-cu126}
      [[ "$build" = cu126 || "$build" = cu128 ]] || exit 2
    fi
    "${PYTHON:-python3.12}" -m venv "$BASE/venv"
    "$py" -m pip install torch==2.8.0 --index-url "https://download.pytorch.org/whl/$build"
    "$py" -m pip install -r requirements-encoders.txt
    "$py" -m pip check
    if [[ "$device" = cuda ]]; then
      "$py" -c 'import torch; print(torch.cuda.get_device_name(0), torch.version.cuda); print(torch.ones(1,device="cuda").item())'
    fi
    HF_HUB_OFFLINE=1 "$py" -m unittest discover -s tests -v
    exit ;;
esac
[[ -x "$py" ]] || { echo "Run setup first"; exit 2; }
case "$action" in
  download) exec bash download_incheon.sh ;;
  models) exec "$py" extract_layers.py --fetch --models "$BASE/models" ;;
  prepare|prepare-record)
    args=(--events "$BASE/events.csv")
    if [[ "$action" = prepare-record ]]; then args=(--record-only); fi
    exec "$py" prepare_incheon.py --source "$BASE/downloads" --out "$prepared" "${args[@]}" ;;
  smoke) exec "$py" run_layers.py --synthetic --run-dir "$BASE/smoke" ;;
  check|extract|train|test) ;;
  *) echo "Unknown step $action"; exit 2 ;;
esac
export HF_HUB_OFFLINE=1
group=()
case "$(<"$prepared/unit")" in
  incident) ;;
  record) group=(--record-only); echo "Exploratory recording-level split" ;;
  *) echo "Invalid split unit"; exit 2 ;;
esac
input=(--labels "$prepared/labels" --wav-root "$prepared/wav" --groups "$prepared/split.csv" "${group[@]}")
case "$action" in
  check) "$py" extract_layers.py "${input[@]}" --check-only ;;
  extract) "$py" extract_layers.py "${input[@]}" --models "$BASE/models" --device "$device" --out "$cache" ;;
  train) "$py" run_layers.py --cache "$cache" --suite "${SUITE:-pair}" "${group[@]}" --run-dir "$run" ;;
  test)
    "$py" experiment.py --data "$cache" --suite pair --split test --load-dir "$run/heads" "${group[@]}" --out "$run/test.json"
    "$py" report_calls.py "$run/test.json" "$run/test.md" ;;
esac
