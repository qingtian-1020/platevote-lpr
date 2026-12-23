#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""R3-Independent manifest 校验器（工作包 B 准备工具）。

用法：
    python validate_r3_manifest.py --manifest manifest.csv --image-root r3_independent --out report.json
    python validate_r3_manifest.py --self-test

校验：字段完整性、划分比例、地区/类型/困难条件配额、省份多样性、SHA-256 重复、
pHash 近重复、group_id 跨划分泄漏、图片路径/哈希（提供 image-root 时）。
不修改任何数据文件；只读取 manifest 与图片根目录并输出报告。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REQUIRED_FIELDS = [
    "image_id", "image_path", "split", "group_id", "source_name", "source_license",
    "source_image_id", "sha256", "phash", "region_truth", "plate_type",
    "special_subtype", "plate_text_truth", "truth_level", "province",
    "condition_tags", "bbox_json", "has_plate", "notes",
]
VALID_SPLITS = ("dev", "val", "test_final")
VALID_REGIONS = {"mainland", "hongkong", "macau", "taiwan", "foreign", "unknown"}
VALID_TRUTH = {"strong", "weak", "none"}
CONDITION_TAGS = {
    "low_light", "overexposed", "blur", "tilt", "occlusion", "multi_plate", "foreign_lookalike",
}
PROVINCES = set("京津冀晋蒙辽吉黑沪苏浙皖闽赣鲁豫鄂湘粤桂琼渝川贵云藏陕甘青宁新")
PROVINCE_HARD_CAP = 0.35
PROVINCE_TARGET_CAP = 0.25
MIN_PROVINCES = 20

# 推荐 600 张配额；360 档按 60% 折算并向上取整
REGION_QUOTAS_600 = {
    "mainland": 180, "hongkong": 30, "macau": 30,
    "taiwan": 30, "foreign": 120, "unknown": 30,
}
TYPE_QUOTAS_600 = {
    "大陆普通7位": 100,
    "新能源小型": 35,
    "新能源大型": 35,
    "特殊车牌": 60,
    "多车牌": 20,
}
TAG_QUOTAS_600 = {
    "low_light": 45, "overexposed": 20, "blur": 45,
    "tilt": 45, "occlusion": 45, "foreign_lookalike": 40,
}
NORMAL_TYPES = {"普通蓝牌", "普通黄牌", "普通白牌", "普通黑牌", "普通车牌"}


def _quota_for(quota600: int, tier: int) -> int:
    if tier >= 600:
        return quota600
    return int(math.ceil(quota600 * tier / 600.0))


def _read_manifest(path: str | Path) -> tuple[list[str], list[dict[str, str]]]:
    with open(Path(path), "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), [dict(row) for row in reader]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _phash_distance(a: str, b: str) -> int | None:
    a = (a or "").strip().lower()
    b = (b or "").strip().lower()
    if not a or not b or len(a) != len(b):
        return None
    try:
        return (int(a, 16) ^ int(b, 16)).bit_count()
    except ValueError:
        return None


def _tags(row: dict[str, str]) -> set[str]:
    return {part.strip() for part in str(row.get("condition_tags") or "").split(";") if part.strip()}


def _plate_type_bucket(row: dict[str, str]) -> str | None:
    plate_type = str(row.get("plate_type") or "").strip()
    if plate_type in NORMAL_TYPES:
        return "大陆普通7位"
    if plate_type in ("新能源小型", "新能源大型", "特殊车牌"):
        return plate_type
    return None


def validate_rows(
    header: list[str],
    rows: list[dict[str, str]],
    *,
    image_root: str | Path | None = None,
    tier: int = 360,
    check_files: bool = True,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []

    missing_header = [field for field in REQUIRED_FIELDS if field not in header]
    if missing_header:
        errors.append(f"manifest 缺少必需列：{missing_header}")

    ids: Counter[str] = Counter()
    sha_counter: Counter[str] = Counter()
    phash_rows: list[tuple[str, str]] = []
    groups: defaultdict[str, set[str]] = defaultdict(set)
    split_counts: Counter[str] = Counter()
    region_counts: Counter[str] = Counter()
    type_bucket_counts: Counter[str] = Counter()
    tag_counts: Counter[str] = Counter()
    province_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    no_plate = 0
    truth_counts: Counter[str] = Counter()
    mainland_rows = 0
    root = Path(image_root) if image_root else None

    for idx, row in enumerate(rows, start=2):  # 行号（含表头）
        image_id = str(row.get("image_id") or "").strip()
        if not image_id:
            errors.append(f"第 {idx} 行 image_id 为空")
        else:
            ids[image_id] += 1

        split = str(row.get("split") or "").strip()
        if split not in VALID_SPLITS:
            errors.append(f"第 {idx} 行 split 非法：{split!r}")
        else:
            split_counts[split] += 1

        group_id = str(row.get("group_id") or "").strip()
        if not group_id:
            errors.append(f"第 {idx} 行 group_id 为空")
        elif split in VALID_SPLITS:
            groups[group_id].add(split)

        region = str(row.get("region_truth") or "").strip()
        if region not in VALID_REGIONS:
            errors.append(f"第 {idx} 行 region_truth 非法：{region!r}")
        else:
            region_counts[region] += 1

        truth_level = str(row.get("truth_level") or "").strip()
        if truth_level not in VALID_TRUTH:
            errors.append(f"第 {idx} 行 truth_level 非法：{truth_level!r}")
        else:
            truth_counts[truth_level] += 1

        for tag in _tags(row):
            if tag not in CONDITION_TAGS:
                warnings.append(f"第 {idx} 行未知 condition_tags：{tag!r}")
            else:
                tag_counts[tag] += 1
        bucket = _plate_type_bucket(row)
        if bucket:
            type_bucket_counts[bucket] += 1
        if "multi_plate" in _tags(row):
            type_bucket_counts["多车牌"] += 1

        if str(row.get("has_plate") or "").strip() == "0" or truth_level == "none":
            no_plate += 1
        if str(row.get("source_name") or "").strip():
            source_counts[str(row.get("source_name")).strip()] += 1
        else:
            errors.append(f"第 {idx} 行 source_name 为空")

        province = str(row.get("province") or "").strip()
        if region == "mainland":
            mainland_rows += 1
            hinted = str(row.get("plate_text_truth") or "").strip()[:1]
            if not province and hinted in PROVINCES:
                province = hinted
            if province:
                if province not in PROVINCES:
                    errors.append(f"第 {idx} 行 province 非法：{province!r}")
                else:
                    province_counts[province] += 1
            else:
                warnings.append(f"第 {idx} 行 mainland 样本缺少 province 且无法从 plate_text_truth 推导")

        sha = str(row.get("sha256") or "").strip().lower()
        if not sha:
            errors.append(f"第 {idx} 行 sha256 为空")
        else:
            if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
                errors.append(f"第 {idx} 行 sha256 格式非法")
            sha_counter[sha] += 1

        phash = str(row.get("phash") or "").strip()
        if phash:
            phash_rows.append((str(idx), phash))

        image_path = str(row.get("image_path") or "").strip()
        if not image_path:
            errors.append(f"第 {idx} 行 image_path 为空")
        elif check_files and root is not None:
            file_path = root / image_path
            if not file_path.is_file():
                errors.append(f"第 {idx} 行图片不存在：{file_path}")
            elif sha and _sha256_file(file_path) != sha:
                errors.append(f"第 {idx} 行 sha256 与文件不一致：{file_path}")

    if len(rows) < tier:
        errors.append(f"样本总数 {len(rows)} < 目标档 {tier}")
    if len(ids) != len(rows) or any(count > 1 for count in ids.values()):
        dup_ids = [key for key, count in ids.items() if count > 1]
        errors.append(f"image_id 重复：{dup_ids[:10]}")

    # 划分比例 40/20/40，允许 ±max(2, 2%总数) 取整误差
    total = len(rows)
    expected = {"dev": 0.4, "val": 0.2, "test_final": 0.4}
    tolerance = max(2, int(math.ceil(total * 0.02)))
    for split, ratio in expected.items():
        diff = abs(split_counts.get(split, 0) - round(total * ratio))
        if diff > tolerance:
            errors.append(
                f"划分 {split} 数量 {split_counts.get(split, 0)} 偏离 40/20/40 预期（容差 ±{tolerance}）"
            )

    # 配额（总计 + test_final 覆盖）
    split_region: Counter[str] = Counter()
    split_bucket: Counter[str] = Counter()
    split_tag: Counter[str] = Counter()
    split_province: Counter[str] = Counter()
    for row in rows:
        if str(row.get("split") or "").strip() != "test_final":
            continue
        split_region[str(row.get("region_truth") or "").strip()] += 1
        bucket = _plate_type_bucket(row)
        if bucket:
            split_bucket[bucket] += 1
        if "multi_plate" in _tags(row):
            split_bucket["多车牌"] += 1
        for tag in _tags(row):
            if tag in CONDITION_TAGS:
                split_tag[tag] += 1
        if str(row.get("region_truth") or "").strip() == "mainland":
            province = str(row.get("province") or "").strip()
            if not province:
                hinted = str(row.get("plate_text_truth") or "").strip()[:1]
                province = hinted if hinted in PROVINCES else ""
            if province:
                split_province[province] += 1

    quota_report: dict[str, Any] = {"tier": tier, "regions": {}, "types": {}, "tags": {}}
    for region, quota600 in REGION_QUOTAS_600.items():
        need = _quota_for(quota600, tier)
        actual = region_counts.get(region, 0)
        quota_report["regions"][region] = {"need": need, "actual": actual, "test_final": split_region.get(region, 0)}
        if actual < need:
            errors.append(f"地区配额不足：{region} {actual}/{need}")
        if actual and split_region.get(region, 0) < 1:
            errors.append(f"test_final 缺少地区覆盖：{region}")
    for bucket, quota600 in TYPE_QUOTAS_600.items():
        need = _quota_for(quota600, tier)
        actual = type_bucket_counts.get(bucket, 0)
        quota_report["types"][bucket] = {"need": need, "actual": actual, "test_final": split_bucket.get(bucket, 0)}
        if actual < need:
            errors.append(f"类型配额不足：{bucket} {actual}/{need}")
        if actual and split_bucket.get(bucket, 0) < 1:
            errors.append(f"test_final 缺少类型覆盖：{bucket}")
    for tag, quota600 in TAG_QUOTAS_600.items():
        need = _quota_for(quota600, tier)
        actual = tag_counts.get(tag, 0)
        quota_report["tags"][tag] = {"need": need, "actual": actual, "test_final": split_tag.get(tag, 0)}
        if actual < need:
            errors.append(f"困难/风险标签配额不足：{tag} {actual}/{need}")
        if actual and split_tag.get(tag, 0) < 1:
            errors.append(f"test_final 缺少标签覆盖：{tag}")

    # 去重与分组泄漏
    dup_sha = [value for value, count in sha_counter.items() if value and count > 1]
    if dup_sha:
        errors.append(f"存在重复 SHA-256（{len(dup_sha)} 组）：{dup_sha[:5]}")
    near_dups = []
    for i in range(len(phash_rows)):
        for j in range(i + 1, len(phash_rows)):
            a_idx, a_hash = phash_rows[i]
            b_idx, b_hash = phash_rows[j]
            distance = _phash_distance(a_hash, b_hash)
            if distance is not None and distance <= 6:
                near_dups.append({"row_a": a_idx, "row_b": b_idx, "distance": distance})
    if near_dups:
        errors.append(f"存在疑似近重复 pHash（汉明距离≤6，{len(near_dups)} 对）：{near_dups[:5]}")
    leaked_groups = {gid: sorted(splits) for gid, splits in groups.items() if len(splits) > 1}
    if leaked_groups:
        errors.append(f"同一 group_id 跨划分泄漏（{len(leaked_groups)} 组）：{list(leaked_groups.items())[:5]}")

    # 省份多样性
    distinct_provinces = len(province_counts)
    if mainland_rows:
        if distinct_provinces < MIN_PROVINCES:
            errors.append(f"大陆省级简称覆盖 {distinct_provinces} < {MIN_PROVINCES}")
        if "皖" not in province_counts:
            warnings.append("大陆样本中未见 皖；请确认是否刻意排除")
        top_province, top_count = province_counts.most_common(1)[0] if province_counts else ("", 0)
        top_ratio = top_count / mainland_rows if mainland_rows else 0.0
        if top_ratio > PROVINCE_HARD_CAP:
            errors.append(f"单省占比过高：{top_province} {top_count}/{mainland_rows}={top_ratio:.1%} > {PROVINCE_HARD_CAP:.0%}")
        elif top_ratio > PROVINCE_TARGET_CAP:
            warnings.append(f"单省占比超过建议值：{top_province} {top_ratio:.1%} > {PROVINCE_TARGET_CAP:.0%}")
        missing_provinces = sorted(PROVINCES - set(province_counts))
        if missing_provinces:
            warnings.append(f"未覆盖省级简称：{''.join(missing_provinces)}")
    else:
        errors.append("没有 mainland 样本")

    return {
        "passed": not errors,
        "tier": tier,
        "total": total,
        "splits": dict(split_counts),
        "regions": dict(region_counts),
        "types": dict(type_bucket_counts),
        "tags": dict(tag_counts),
        "truth_levels": dict(truth_counts),
        "no_plate_or_none_truth": no_plate,
        "sources": dict(source_counts),
        "provinces": {
            "distinct": distinct_provinces,
            "mainland_samples": mainland_rows,
            "counts": dict(sorted(province_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
            "top": province_counts.most_common(1)[0] if province_counts else None,
        },
        "test_final_coverage": {
            "regions": dict(split_region),
            "types": dict(split_bucket),
            "tags": dict(split_tag),
            "provinces": dict(split_province),
        },
        "quotas": quota_report,
        "duplicates": {"sha256_groups": len(dup_sha), "phash_near_pairs": len(near_dups)},
        "group_leaks": len(leaked_groups),
        "errors": errors,
        "warnings": warnings,
    }


def _write_self_test_manifest(path: Path) -> None:
    """生成 360 行自检清单（无真实图片），覆盖所有配额与划分。"""
    regions_base = ["hongkong"] * 18 + ["macau"] * 18 + ["taiwan"] * 18 + ["foreign"] * 72 + ["unknown"] * 18
    regions_base += ["mainland"] * 216
    assert len(regions_base) == 360
    # gcd(7, 360)=1，用步长 7 置换打散，使各地区/类型/省份覆盖所有划分
    regions = [regions_base[(i * 7) % 360] for i in range(360)]
    assert sorted(regions) == sorted(regions_base)
    # 类型分配：大陆普通 120、新能源小型 30、新能源大型 30、特殊 36
    mainland_types = (
        ["普通蓝牌"] * 100 + ["普通黄牌"] * 20 + ["新能源小型"] * 30
        + ["新能源大型"] * 30 + ["特殊车牌"] * 36
    )
    assert len(mainland_types) == 216
    provinces = list("京津冀晋蒙辽吉黑沪苏浙皖闽赣鲁豫鄂湘粤桂琼渝川贵云")  # 25 个
    assert len(provinces) >= 24
    tags = (
        ["low_light"] * 27 + ["overexposed"] * 12 + ["blur"] * 27 + ["tilt"] * 27
        + ["occlusion"] * 27 + ["foreign_lookalike"] * 24 + ["multi_plate"] * 12
    )
    # 每个标签独立均匀铺到 360 行上，保证 dev/val/test_final 都覆盖
    row_tags: list[list[str]] = [[] for _ in range(360)]
    for tag in dict.fromkeys(tags):
        need = tags.count(tag)
        for j in range(need):
            idx = min(359, int((j + 0.5) * 360 / need))
            row_tags[idx].append(tag)

    rows = []
    m_idx = 0
    normal_idx = 0
    for i, region in enumerate(regions):
        split = "dev" if i < 144 else ("val" if i < 216 else "test_final")
        if region == "mainland":
            plate_type = mainland_types[(m_idx * 89) % len(mainland_types)]
            province = provinces[m_idx % len(provinces)]
            if plate_type in NORMAL_TYPES:
                plate_text = f"{province}A{normal_idx:05d}"[-7:]
                normal_idx += 1
            elif plate_type == "新能源小型":
                plate_text = f"{province}D{m_idx:05d}"[-8:]
            elif plate_type == "新能源大型":
                plate_text = f"{province}A{m_idx:04d}D"[-8:]
            else:
                plate_text = f"{province}A{m_idx:04d}警"[-7:]
            truth = "strong"
            m_idx += 1
        else:
            plate_type = {"hongkong": "香港车牌", "macau": "澳门车牌", "taiwan": "台湾车牌",
                          "foreign": "外国车牌", "unknown": "未知"}[region]
            province = ""
            plate_text = ""
            truth = "none" if region == "unknown" else "weak"
        sha = hashlib.sha256(f"self-test-{i}".encode()).hexdigest()
        rows.append({
            "image_id": f"r3_{i + 1:06d}",
            "image_path": f"images/{split}/r3_{i + 1:06d}.jpg",
            "split": split,
            "group_id": f"g_{i + 1:06d}",
            "source_name": "self-test-source",
            "source_license": "self-test",
            "source_image_id": f"src_{i + 1:06d}",
            "sha256": sha,
            "phash": "",
            "region_truth": region,
            "plate_type": plate_type,
            "special_subtype": "警" if plate_type == "特殊车牌" else "",
            "plate_text_truth": plate_text,
            "truth_level": truth,
            "province": province,
            "condition_tags": ";".join(row_tags[i]),
            "bbox_json": "[]",
            "has_plate": "0" if region == "unknown" else "1",
            "notes": "self-test",
        })
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REQUIRED_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="R3-Independent manifest 校验器")
    parser.add_argument("--manifest", help="manifest CSV 路径")
    parser.add_argument("--image-root", default=None, help="图片根目录（用于检查路径/哈希）")
    parser.add_argument("--out", default=None, help="输出 JSON 报告路径")
    parser.add_argument("--tier", type=int, default=360, choices=[360, 600], help="目标规模档（默认 360 最低档）")
    parser.add_argument("--self-test", action="store_true", help="运行内置 360 行自检")
    args = parser.parse_args()

    if args.self_test:
        # 本环境的 tempfile.gettempdir() 指向仓库根目录，自检清单直接保存为本工作包内的固定夹具
        manifest = Path(__file__).resolve().parent / "self_test_manifest_360.csv"
        _write_self_test_manifest(manifest)
        header, rows = _read_manifest(manifest)
        report = validate_rows(header, rows, image_root=None, tier=360, check_files=False)
        report["self_test"] = True
        text = json.dumps(report, ensure_ascii=False, indent=2)
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8")
        print(text)
        return 0 if report["passed"] else 1

    if not args.manifest:
        parser.error("需要 --manifest 或 --self-test")
    header, rows = _read_manifest(args.manifest)
    check_files = args.image_root is not None
    report = validate_rows(header, rows, image_root=args.image_root, tier=args.tier, check_files=check_files)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())