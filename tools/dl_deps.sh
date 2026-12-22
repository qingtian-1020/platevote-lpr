#!/bin/bash
# 并行下载缺失依赖到 tools/wheels/<group>（不装包，避免 GPU/内存竞争；pip 自身不并行）
cd "D:/项目/数据结构-车牌识别" || exit 1
PY=".venv/Scripts/python.exe"
W="tools/wheels"
mkdir -p "$W" "tools/tmp"
# 沙箱给的系统 Temp 目录权限受限，pip 临时文件必须落到工作区
export TMP="D:/项目/数据结构-车牌识别/tools/tmp"
export TEMP="$TMP"
export TMPDIR="$TMP"
export PIP_CACHE_DIR="D:/项目/数据结构-车牌识别/tools/tmp/pip-cache"
# 复用上次已下载完成的 wheel
for f in opencv_python-*.whl pyside6-6.12.1-*.whl pyside6_addons-*.whl ultralytics-*.whl; do
  [ -f "tools/tmp/pip-unpack-rfy48ewv/$f" ] && cp -n "tools/tmp/pip-unpack-rfy48ewv/$f" "$W/" 2>/dev/null
done
dl() {
  local grp="$1"; shift
  mkdir -p "$W/$grp"
  "$PY" -m pip download --no-cache-dir --timeout 45 --retries 8 -d "$W/$grp" "$@" > "$W/$grp.log" 2>&1
  echo "$grp rc=$?" >> "$W/summary.log"
}
rm -f "$W/summary.log"
# 组1：PySide6 全家桶（最大，单独一条连接）
dl pyside --only-binary=:all: "pyside6-essentials==6.12.1" "shiboken6==6.12.1" "pyside6==6.12.1" "pyside6-addons==6.12.1" &
P1=$!
# 组2：pytest 等轻量 + 数据/图表
dl light --only-binary=:all: pytest openpyxl psutil &
P2=$!
# 组3：pandas + matplotlib（含依赖）
dl dataviz --only-binary=:all: pandas matplotlib &
P3=$!
# 组4：onnx + onnxruntime
dl onnx --only-binary=:all: onnx onnxruntime &
P4=$!
wait $P1 $P2 $P3 $P4
echo "ALL DONE" >> "$W/summary.log"
cat "$W/summary.log"
ls -la "$W" "$W"/*/ 2>/dev/null | grep -E "\.whl|:" | head -60
