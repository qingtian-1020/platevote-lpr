#!/usr/bin/env bash
# 冻结 B（2026-12-22 21:16）后的最终全量重跑：冻结快照 → --all（含 benchmark final GPU/CPU）→ 健康检查。
# 注意：按用户 21:15 左右指示「先不撰写技术报告与交付文档」，本脚本不运行 build_experiment_report.py
#       （不写 docs/experiment_report.md）；其余数据产物（JSON/CSV/数据 md/exp 图）照常生成。
# 用法: bash scripts/experiments/run_final_b.sh [log]
set -u
ROOT="D:/项目/数据结构-车牌识别"
cd "$ROOT" || exit 2
TAG="B"
LOG="${1:-tools/exp_final_rerun_B.log}"
PY=".venv/Scripts/python.exe"
export PYTHONPATH="D:/项目/数据结构-车牌识别/tools/pyfix"
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
mkdir -p tools
: > "$LOG"
START="$(date '+%Y-%m-%d %H:%M:%S')"
echo "=== final B START $START tag=$TAG" | tee -a "$LOG"

"$PY" scripts/experiments/freeze_snapshot.py --tag "$TAG" 2>&1 | tee -a "$LOG"
FRC=${PIPESTATUS[0]}
if [ "$FRC" -ne 0 ]; then
  echo "=== ABORT: freeze_snapshot exit=$FRC @ $(date '+%H:%M:%S')" | tee -a "$LOG"
  exit 3
fi

"$PY" scripts/run_experiments.py --all --no-report 2>&1 | tee -a "$LOG"
RC=${PIPESTATUS[0]}
echo "=== run_experiments exit=$RC @ $(date '+%H:%M:%S')" | tee -a "$LOG"

"$PY" scripts/experiments/rerun_health.py --snapshot-dir "results/reports/snapshot_$TAG" --started-at "$START" --log "$LOG" 2>&1 | tee -a "$LOG"
HRC=${PIPESTATUS[0]}

END="$(date '+%H:%M:%S')"
echo "=== DONE $END rc=$RC health=$HRC (report 未运行：用户要求暂不写交付文档)" | tee -a "$LOG"
exit "$RC"
