#!/usr/bin/env bash
# 优化后最终重跑（final）一键脚本：冻结快照 → 全量实验与基准 → 健康检查 → 重建报告。
# 用法: bash scripts/experiments/run_final.sh [tag]    （tag 默认当前 HHhMM；快照目录须不存在）
# 日志: tools/exp_final_rerun.log（每次运行截断重写，供 rerun_health 扫 OOM 关键词）
set -u
ROOT="D:/项目/数据结构-车牌识别"
cd "$ROOT" || exit 2
TAG="${1:-$(date +%Hh%M)}"
LOG="tools/exp_final_rerun.log"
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
echo "=== final rerun START $START tag=$TAG" | tee -a "$LOG"

"$PY" scripts/experiments/freeze_snapshot.py --tag "$TAG" 2>&1 | tee -a "$LOG"
FRC=${PIPESTATUS[0]}
if [ "$FRC" -ne 0 ]; then
  echo "=== ABORT: freeze_snapshot exit=$FRC @ $(date '+%H:%M:%S')" | tee -a "$LOG"
  exit 3
fi

"$PY" scripts/run_experiments.py --all 2>&1 | tee -a "$LOG"
RC=${PIPESTATUS[0]}
echo "=== run_experiments exit=$RC @ $(date '+%H:%M:%S')" | tee -a "$LOG"

"$PY" scripts/experiments/rerun_health.py --snapshot-dir "results/reports/snapshot_$TAG" --started-at "$START" --log "$LOG" 2>&1 | tee -a "$LOG"
HRC=${PIPESTATUS[0]}

# 重建报告（§1.4 读取 rerun_health.json；若 --all 已失败则保留失败前产物）
"$PY" scripts/experiments/build_experiment_report.py 2>&1 | tee -a "$LOG"
RRC=${PIPESTATUS[0]}

END="$(date '+%H:%M:%S')"
echo "=== DONE $END rc=$RC health=$HRC report=$RRC" | tee -a "$LOG"
exit "$RC"
