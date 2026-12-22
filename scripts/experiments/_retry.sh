#!/usr/bin/env bash
# 实验子任务重试包装：Windows 下偶发 WinError 1455（页面文件不足）/ CUDA 瞬时错误时自动重试。
# 用法：bash scripts/experiments/_retry.sh <logfile> <max_attempts> <cmd...>
set -u
LOG="$1"; shift
MAX="$1"; shift
mkdir -p "$(dirname "$LOG")"
cd "$(dirname "$0")/../.." || exit 90
export PYTHONPATH="tools/pyfix:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED=1
for attempt in $(seq 1 "$MAX"); do
  echo "=== attempt $attempt/$MAX @ $(date +%H:%M:%S): $*" | tee -a "$LOG"
  "$@" >> "$LOG" 2>&1
  code=$?
  if [ "$code" -eq 0 ]; then
    echo "=== OK @ $(date +%H:%M:%S) (attempt $attempt)" | tee -a "$LOG"
    exit 0
  fi
  echo "=== FAILED code=$code @ $(date +%H:%M:%S) (attempt $attempt)" | tee -a "$LOG"
  sleep 6
done
echo "=== GAVE UP after $MAX attempts @ $(date +%H:%M:%S)" | tee -a "$LOG"
exit 1
