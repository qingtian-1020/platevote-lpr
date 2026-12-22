#!/usr/bin/env python
"""「数据结构-车牌识别」实验总编排：一键重跑冒烟 / 消融 / 单项 / 全部实验。

用法（在项目根目录，用项目 venv 的 python）：
    .venv/Scripts/python.exe scripts/run_experiments.py --smoke
    .venv/Scripts/python.exe scripts/run_experiments.py --ablation
    .venv/Scripts/python.exe scripts/run_experiments.py --exp 1,10
    .venv/Scripts/python.exe scripts/run_experiments.py --all          # 默认，全量
    .venv/Scripts/python.exe scripts/run_experiments.py --exp 11 --no-figures --no-report

选项：
    --smoke            只跑冒烟探针 scripts/experiments/smoke_probe.py（→ results/reports/smoke_probe.json）
    --ablation         只跑 BGR/RGB 消融批次（--job ablation）并重算 analysis/图/报告
                        （盲测 30 行来自 exp12 pass1；若尚未跑过 exp12，exp01/07/08/09 的 blind 部分会缺失，
                         请用 --all 或 --exp 1,7,8,9 补跑 exp12；见报告「可复现命令」）
    --exp 1,10,...     只跑指定实验（自动补齐依赖的原始批次）
    --diag             只跑 C2/C3/C4 检测/角点诊断：tools/tmp/exp_det_recall.py → build_det_diag.py
    --benchmark        只跑单图性能基准 final（benchmark.py --tag final，GPU + CPU，自动重建 performance_report.md）
    --all              全量：detection → main → exp10 → ablation → timing GPU → timing CPU →
                       stability → diag（C2/C3/C4 检测诊断）→ benchmark final GPU → benchmark final CPU →
                       analysis → results_md → before_after → figures → report（默认行为）
    --skip-diag        全量时跳过 diag 步骤
    --skip-benchmark   全量时跳过 benchmark final 两步
    --no-figures       跳过 docs/figures/exp_*.png 生成
    --no-report        跳过 docs/experiment_report.md 生成
    --cpu-repeats N    exp11 CPU 重复次数（默认 3，与 GPU 一致；口径须在报告中披露）
    --attempts N       每个原始批次的尝试次数（默认 4；OOM 污染或非零退出会重试）
    --list             只打印步骤与依赖，不执行

实验 → 原始批次依赖（--exp 自动补齐）：
    exp01–exp09  → detection + main（+ exp01/07/08/09 需要 exp12 pass1 提供 blind 30 行）
    exp10        → exp10（none/legacy_fixed 各 280；adaptive 复用 main）
    exp11        → timing_gpu + timing_cpu
    exp12        → stability（全量 400 × 2 遍；pass1 计指标 + blind 30）
    ablation     → ablation（仅 --ablation / --all）
    smoke        → smoke（仅 --smoke / --all）

数据健康：每个批次跑完自动调用 scripts/experiments/check_health.py 扫描 OOM 污染
（OpenCV/numpy `Insufficient memory` 等）；发现污染则重跑该批次（最多 --attempts 次），
避免把内存不足误记成模型失败（2026-12-22 15:45 main 首跑与 exp10 首跑曾各遇到一次）。

确定性：所有步骤固定顺序、无随机采样/无随机种子依赖；同配置同权重同输入应逐图一致
（exp11/exp12 内含重复一致性校验，analysis 内校验 master vs pass1）。
串行执行：所有重任务顺序运行、不并发（本机 16GB 内存 + 8GB 显存，并发会 OOM）。
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "results" / "experiments"
PY = sys.executable
PYTHONPATH = str(ROOT / "tools" / "pyfix")

# 步骤定义：name -> (脚本, 额外参数, 产物健康检查文件[相对 results/experiments], 描述)
STEPS: dict[str, dict] = {
    "detection": {
        "cmd": ["scripts/experiments/detection_pass.py"],
        "health": ["detection/raw_detections.json"],
        "desc": "检测阶段单独跑：221 行 GT 框样本（PlateDetector conf=0.10），供检测指标复用",
    },
    "main": {
        "cmd": ["scripts/experiments/run_batch.py", "--job", "main"],
        "health": ["master/per_sample.json"],
        "desc": "非 blind 主批 370 行（RGB + adaptive + crop 直通 + region hint + auto）",
    },
    "exp10": {
        "cmd": ["scripts/experiments/run_batch.py", "--job", "exp10"],
        "health": ["exp10/mode_none_per_sample.json", "exp10/mode_legacy_fixed_per_sample.json"],
        "desc": "增强 A/B：dev 280 行 × none / legacy_fixed 两模式（adaptive 复用 main）",
    },
    "ablation": {
        "cmd": ["scripts/experiments/run_batch.py", "--job", "ablation"],
        "health": ["ablation/per_sample.json"],
        "desc": "BGR vs RGB 消融：dev 大陆可靠 175（车辆 133 + 裁剪 42），仅 channel_order 不同",
    },
    "timing_gpu": {
        "cmd": ["scripts/experiments/run_timing.py", "--device", "cuda:0", "--repeats", "3"],
        "health": ["exp11/gpu_per_sample.json"],
        "desc": "exp11 GPU 耗时：dev 280（车辆 210 / 裁剪 70），warmup + 3 次重复",
    },
    "timing_cpu": {
        "cmd": ["scripts/experiments/run_timing.py", "--device", "cpu"],
        "health": ["exp11/cpu_per_sample.json"],
        "desc": "exp11 CPU 耗时：同 280 行、同重复次数",
    },
    "stability": {
        "cmd": ["scripts/experiments/run_stability.py"],
        "health": ["exp12/pass1_per_sample.json", "exp12/pass2_per_sample.json"],
        "desc": "exp12 批量稳定性：全量 400 行连续两遍 + 内存/耗时漂移（pass1 计指标 + blind 30）",
    },
    # ── 以下为「优化后最终版」补充步骤（task-11；不属于 exp01–exp12 的原始依赖）──
    "diag": {
        "cmd": ["tools/tmp/exp_det_recall_v2.py", "--cats", "C2,C3,C4", "--half", "0"],
        "post_cmd": ["scripts/experiments/build_det_diag.py"],
        "health": [],
        "desc": "C2/C3/C4 检测/角点诊断重跑（只读，dataset-analyst 脚本）→ tools/tmp/exp_det_recall.json → results/reports/detection_diag_c2_c3_c4.{json,md}",
    },
    "benchmark_gpu": {
        "cmd": ["scripts/benchmark.py", "--tag", "final", "--device", "cuda:0"],
        "health": [],
        "desc": "单图性能基准 final / GPU（v001,p001,p031；warmup 20 + 100 次；含 perf 报告重建）",
    },
    "benchmark_cpu": {
        "cmd": ["scripts/benchmark.py", "--tag", "final", "--device", "cpu"],
        "health": [],
        "desc": "单图性能基准 final / CPU（同样本、同次数；含 perf 报告重建）",
    },
}
# 实验 → 依赖的原始批次（按执行顺序）
EXP_DEPS: dict[int, list[str]] = {
    1: ["detection", "main", "stability"],
    2: ["detection", "main"],
    3: ["detection", "main"],
    4: ["detection", "main"],
    5: ["detection", "main"],
    6: ["detection", "main"],
    7: ["main", "stability"],
    8: ["main", "stability"],
    9: ["detection", "main", "stability"],
    10: ["main", "exp10"],
    11: ["timing_gpu", "timing_cpu"],
    12: ["stability"],
}
STEP_ORDER = [
    "detection", "main", "exp10", "ablation", "timing_gpu", "timing_cpu", "stability",
    "diag", "benchmark_gpu", "benchmark_cpu",
]
STEP_ORDER_EXP = ["detection", "main", "exp10", "ablation", "timing_gpu", "timing_cpu", "stability"]
POST_STEPS = ["analysis", "results_md", "before_after", "figures", "report"]

POST_CMD = {
    "analysis": ["scripts/experiments/analysis.py"],
    "results_md": ["scripts/experiments/build_results_md.py"],
    "before_after": ["scripts/experiments/before_after_optimization.py"],
    "figures": ["scripts/experiments/make_figures.py"],
    "report": ["scripts/experiments/build_experiment_report.py"],
}
POST_DESC = {
    "analysis": "汇总分析 → results/reports/experiment_results.json",
    "results_md": "机器可读结果转 Markdown → results/reports/experiment_results.md",
    "before_after": "优化前后对比（baseline_v1 ↔ final）→ results/reports/before_after_optimization.{md,json}",
    "figures": "图表 → docs/figures/exp_*.png",
    "report": "实验报告 → docs/experiment_report.md",
}
# 仅全量（--all/默认）或 --ablation 时运行的后处理（需要完整数据）
FULL_POST_ONLY = {"results_md", "before_after"}


def _env() -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = PYTHONPATH + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    # CPU 基准/实验的线程数可复现性：固定 BLAS/OpenMP 线程（lead 约定 8；见 docs/experiment_report.md §1.3）
    env.setdefault("OPENBLAS_NUM_THREADS", "8")
    env.setdefault("OMP_NUM_THREADS", "8")
    return env


def _tail(path: Path, n: int = 12) -> str:
    if not path.exists():
        return "（无日志）"
    raw = path.read_bytes()[-4000:]
    try:
        txt = raw.decode("utf-8", errors="replace")
    except Exception:
        txt = raw.decode("gbk", errors="replace")
    lines = [ln for ln in txt.replace("\r", "").splitlines() if ln.strip()]
    return "\n".join(lines[-n:])


def run_health(files: list[str]) -> bool:
    """调用 check_health.py 检查给定产物是否有 OOM 污染；健康返回 True。"""
    if not files:
        return True
    cmd = [PY, "scripts/experiments/check_health.py", "--json"]
    for f in files:
        cmd += ["--file", str(EXP_DIR / f)]
    p = subprocess.run(cmd, cwd=ROOT, env=_env(), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode == 0:
        return True
    print("  [健康检查] 发现 OOM 污染记录：")
    try:
        import json as _json
        data = _json.loads(p.stdout)
        for f in data.get("files", []):
            if f.get("oom"):
                print(f"    - {f['file']}: oom={f['oom']} 例 {[h['id'] for h in f['hits'][:6]]}")
    except Exception:
        print(p.stdout[-800:])
    return False


def run_step(name: str, cmd: list[str], log_name: str, health: list[str], attempts: int,
             post_cmd: list[str] | None = None) -> bool:
    """运行一个子步骤（带日志、重试、OOM 健康检查）；post_cmd 为成功后的串联后处理（如 build_det_diag）。"""
    log = ROOT / "tools" / f"exp_{log_name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = _env()
    for attempt in range(1, attempts + 1):
        t0 = time.time()
        with log.open("a", encoding="utf-8", errors="replace") as f:
            f.write(f"\n=== [{time.strftime('%H:%M:%S')}] attempt {attempt}/{attempts}: {' '.join(cmd)}\n")
            f.flush()
            p = subprocess.run([PY, "-u", *cmd], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
            f.write(f"=== exit={p.returncode} @ {time.strftime('%H:%M:%S')} ({time.time() - t0:.1f}s)\n")
        dt = time.time() - t0
        if p.returncode != 0:
            print(f"  ✗ 退出码 {p.returncode}（{dt:.1f}s）；日志尾部：\n{_tail(log)}")
            if attempt < attempts:
                print(f"  → {6}s 后重试（attempt {attempt + 1}/{attempts}）")
                time.sleep(6)
            continue
        if not run_health(health):
            print(f"  ✗ 健康检查未通过（OOM 污染）；日志 {log.relative_to(ROOT)}")
            if attempt < attempts:
                print(f"  → 重跑整批以避免污染（attempt {attempt + 1}/{attempts}）")
                time.sleep(6)
            continue
        if post_cmd:
            tp = time.time()
            with log.open("a", encoding="utf-8", errors="replace") as f:
                f.write(f"\n=== [{time.strftime('%H:%M:%S')}] post: {' '.join(post_cmd)}\n")
                f.flush()
                pp = subprocess.run([PY, "-u", *post_cmd], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
                f.write(f"=== post exit={pp.returncode} @ {time.strftime('%H:%M:%S')} ({time.time() - tp:.1f}s)\n")
            if pp.returncode != 0:
                print(f"  ✗ 后处理失败（exit {pp.returncode}）；日志尾部：\n{_tail(log)}")
                return False
            print(f"  ✓ 完成（{dt:.1f}s；后处理 {post_cmd[0]} {time.time() - tp:.1f}s；健康检查：{', '.join(health) or '无'}）")
            return True
        print(f"  ✓ 完成（{dt:.1f}s；健康检查通过：{', '.join(health) or '无'}）")
        return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser(
        description="车牌识别项目实验总编排（一键重跑）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--smoke", action="store_true", help="只跑冒烟探针")
    ap.add_argument("--ablation", action="store_true", help="只跑 BGR/RGB 消融 + 重算 analysis/图/报告")
    ap.add_argument("--diag", action="store_true", help="只跑 C2/C3/C4 检测/角点诊断（exp_det_recall → build_det_diag）")
    ap.add_argument("--benchmark", action="store_true", help="只跑单图性能基准 final（GPU + CPU；自动重建 performance_report.md）")
    ap.add_argument("--exp", default=None, help="只跑指定实验，逗号分隔，如 1,10 或 11")
    ap.add_argument("--all", action="store_true", help="全量（默认）")
    ap.add_argument("--skip-diag", action="store_true", help="全量时跳过 diag 步骤")
    ap.add_argument("--skip-benchmark", action="store_true", help="全量时跳过 benchmark final 两步")
    ap.add_argument("--no-figures", action="store_true", help="跳过 docs/figures/exp_*.png")
    ap.add_argument("--no-report", action="store_true", help="跳过 docs/experiment_report.md")
    ap.add_argument("--cpu-repeats", type=int, default=3, help="exp11 CPU 重复次数（默认 3）")
    ap.add_argument("--attempts", type=int, default=4, help="原始批次尝试次数（默认 4）")
    ap.add_argument("--list", action="store_true", help="只打印步骤与依赖")
    args = ap.parse_args()

    # ── 解析步骤 ──────────────────────────────────────────────
    if args.smoke:
        cmd = [PY, "scripts/experiments/smoke_probe.py"]
        if args.list:
            print("smoke: 冒烟探针（2 张 C1 + P1/P2/P5 各 2 张 + BGR/RGB 对照）")
            return 0
        print("== 冒烟探针：2 张 C1 + P1/P2/P5 各 2 张 + BGR/RGB 对照")
        env = _env()
        p = subprocess.run(cmd, cwd=ROOT, env=env)
        return p.returncode

    selected: set[str] = set()
    full_mode = False
    if args.ablation:
        selected.add("ablation")
        exps: list[int] = []
        full_mode = True
    elif args.diag:
        selected.add("diag")
        exps = []
    elif args.benchmark:
        selected.update(["benchmark_gpu", "benchmark_cpu"])
        exps = []
    elif args.exp:
        try:
            exps = sorted({int(x) for x in args.exp.replace("，", ",").split(",") if x.strip()})
        except ValueError:
            print(f"--exp 参数无法解析：{args.exp!r}（示例：--exp 1,10）")
            return 2
        bad = [e for e in exps if e not in EXP_DEPS]
        if bad:
            print(f"未知实验编号：{bad}（有效范围 1–12）")
            return 2
        for e in exps:
            selected.update(EXP_DEPS[e])
    else:  # --all 或默认
        exps = list(range(1, 13))
        selected.update(STEP_ORDER)
        if args.skip_diag:
            selected.discard("diag")
        if args.skip_benchmark:
            selected.discard("benchmark_gpu")
            selected.discard("benchmark_cpu")
        selected.add("ablation")
        full_mode = True

    steps = [s for s in STEP_ORDER if s in selected]
    post = []
    for p in POST_STEPS:
        if p in FULL_POST_ONLY and not full_mode:
            continue
        if p == "figures" and args.no_figures:
            continue
        if p == "report" and args.no_report:
            continue
        post.append(p)

    if args.list:
        print("实验：", ("全量 exp01–exp12" if exps == list(range(1, 13)) else (", ".join(f"exp{e:02d}" for e in exps) or "（无）")))
        for s in steps:
            print(f"  原始批次 {s:10s} <- {STEPS[s]['desc']}")
        for p in post:
            print(f"  后处理   {p:10s} <- {POST_DESC[p]}")
        return 0

    print("=" * 72)
    print("实验编排：", ("全量 exp01–exp12" if exps == list(range(1, 13)) else (", ".join(f"exp{e:02d}" for e in exps) or "（仅补充步骤）")))
    print("原始批次：", ", ".join(steps) if steps else "（无）")
    print("后处理  ：", ", ".join(post) if post else "（无）")
    print("=" * 72)
    t_all = time.time()
    failed: list[str] = []

    for s in steps:
        spec = STEPS[s]
        cmd = list(spec["cmd"])
        if s == "timing_cpu":
            cmd = ["scripts/experiments/run_timing.py", "--device", "cpu", "--repeats", str(args.cpu_repeats)]
        print(f"\n[{s}] {spec['desc']}")
        if not run_step(s, cmd, s, spec["health"], args.attempts, post_cmd=spec.get("post_cmd")):
            failed.append(s)
            print(f"!! 步骤 {s} 失败，停止后续步骤（先看 tools/exp_{s}.log 定位）；已完成产物保留。")
            return 1

    # 分析前统一健康检查：任何原始产物有 OOM 污染都不允许进入 analysis
    all_raw = [f for s in steps for f in STEPS[s]["health"]]
    if all_raw and not run_health(all_raw):
        print("!! 原始产物仍存在 OOM 污染，终止（不要用被污染的数据出指标）。")
        return 1

    for p in post:
        cmd = POST_CMD[p]
        print(f"\n[{p}] {POST_DESC[p]}")
        log = ROOT / "tools" / f"exp_{p}.log"
        with log.open("a", encoding="utf-8", errors="replace") as f:
            f.write(f"\n=== [{time.strftime('%H:%M:%S')}] {' '.join(cmd)}\n")
            f.flush()
            rc = subprocess.run([PY, "-u", *cmd], cwd=ROOT, env=_env(), stdout=f, stderr=subprocess.STDOUT).returncode
            f.write(f"=== exit={rc} @ {time.strftime('%H:%M:%S')}\n")
        if rc != 0:
            print(f"  ✗ 失败（exit {rc}）；日志尾部：\n{_tail(log)}")
            failed.append(p)
        else:
            print(f"  ✓ 完成（日志 tools/exp_{p}.log）")

    print("\n" + "=" * 72)
    print(f"总耗时 {time.time() - t_all:.1f}s；" + ("全部完成 ✓" if not failed else f"失败步骤：{failed}"))
    print("关键产物：")
    print("  results/reports/experiment_results.json       全部关键数字（机器可读）")
    print("  results/reports/experiment_results.md         同上（Markdown 摘要）")
    print("  results/reports/channel_order_ablation.json   BGR/RGB 消融结论")
    print("  results/reports/before_after_optimization.*   优化前后对比（baseline_v1 ↔ final）")
    print("  results/reports/benchmark_summary.json        单图性能基准（final）")
    print("  results/reports/detection_diag_c2_c3_c4.*     C2/C3/C4 检测诊断")
    print("  results/experiments/expNN/metrics.json + per_sample.csv")
    print("  docs/experiment_report.md                     实验报告")
    print("  docs/figures/exp_*.png                        图表")
    print("=" * 72)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
