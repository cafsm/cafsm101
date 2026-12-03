# -*- coding: utf-8 -*-
"""
数据集清点脚本 —— 拿到网盘数据后的第一步。

作用：
  1. 扫描原始目录，列出所有影像文件（NIfTI / MHA / NRRD / DICOM 目录）
  2. 报告每个文件的维度、体素间距、数据类型、值域
  3. 自动猜测每个文件是 CT / MR / 分割标签
  4. 按文件名分组，推测 CT-MR 配对关系
  5. 输出 CSV 供后续核对

用法：
    python 03_代码/data/inspect_dataset.py --root "路径/到/raw" --out 09_临时/数据清点.csv

⚠️ 本脚本只读，不会修改任何数据。
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import SimpleITK as sitk

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

IMG_EXT = (".nii.gz", ".nii", ".mha", ".mhd", ".nrrd")


# --------------------------------------------------------------------------
def find_files(root: Path) -> tuple[list[Path], list[Path]]:
    """返回 (影像文件列表, 疑似 DICOM 序列目录列表)。"""
    images: list[Path] = []
    dcm_dirs: list[Path] = []

    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        low = p.name.lower()
        if low.endswith(IMG_EXT):
            images.append(p)

    # DICOM：目录里有一堆无扩展名的文件，且是医学影像常见情况
    for d in sorted({p.parent for p in root.rglob("*") if p.is_file()}):
        files = [f for f in d.iterdir() if f.is_file()
                 and f.suffix == "" and f.name != "desktop.ini"]
        if len(files) >= 20:
            dcm_dirs.append(d)

    return images, dcm_dirs


def guess_modality(path: Path, arr: np.ndarray) -> str:
    """猜 CT / MR / label。先看文件名，再看数值特征。"""
    name = path.name.lower()
    parent = path.parent.name.lower()
    tag = f"{parent}/{name}"

    # --- 文件名关键词优先 ---
    if re.search(r"(label|seg|mask|roi|gt)", tag):
        return "label?"
    if re.search(r"(^|[^a-z])(ct|сt)([^a-z]|$)", tag):
        return "CT?"
    if re.search(r"(^|[^a-z])(mr|mri)([^a-z]|$)", tag):
        return "MR?"
    if re.search(r"(pseudo|synth|fake)", tag):
        return "MR?(伪)"

    # --- 数值特征兜底 ---
    uniq = np.unique(arr[:: max(1, arr.size // 200000)])          # 抽样
    if len(uniq) <= 10 and np.allclose(uniq, np.round(uniq)):
        return "label?"
    if arr.min() < -200:                                          # CT 有空气 -1000 HU
        return "CT?"
    if arr.min() >= 0 and arr.max() > 50:
        return "MR?"
    return "?"


def stats(path: Path) -> dict:
    img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(img)

    row = {
        "file": str(path),
        "name": path.name,
        "size_xyz": "x".join(str(v) for v in img.GetSize()),
        "spacing_xyz": "x".join(f"{v:.3f}" for v in img.GetSpacing()),
        "dtype": str(arr.dtype),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "n_unique_sample": int(len(np.unique(arr[:: max(1, arr.size // 100000)]))),
        "modality_guess": guess_modality(path, arr),
        "unique_values": "",
    }

    # 疑似标签：把实际标签值列出来（这是最关键的核对信息）
    uniq_all = np.unique(arr)
    if len(uniq_all) <= 20:
        row["unique_values"] = ",".join(str(int(v)) for v in uniq_all)
        # 每个标签值的体素数
        counts = {int(v): int((arr == v).sum()) for v in uniq_all}
        row["label_counts"] = "; ".join(f"{k}:{v}" for k, v in sorted(counts.items()))
    else:
        row["label_counts"] = ""

    return row


# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="原始数据根目录")
    ap.add_argument("--out", default=None, help="CSV 输出路径")
    args = ap.parse_args()

    root = Path(args.root)
    if not root.exists():
        print(f"[X] 目录不存在: {root}")
        return 1

    print(f"扫描: {root}")
    print("=" * 78)

    images, dcm_dirs = find_files(root)
    print(f"找到影像文件 {len(images)} 个")
    if dcm_dirs:
        print(f"找到疑似 DICOM 序列目录 {len(dcm_dirs)} 个:")
        for d in dcm_dirs[:20]:
            n = len([f for f in d.iterdir() if f.is_file()])
            print(f"    {d}  ({n} 个文件)")

    if not images:
        print("\n[X] 没找到 NIfTI/MHA/NRRD 文件。")
        if dcm_dirs:
            print("    → 数据可能是 DICOM 格式，需要先转 NIfTI（用 dcm2niix 或 SimpleITK）。")
        print("    → 也可能数据还没下载，或解压到了别的目录。")
        return 1

    print("\n逐文件统计中 ...")
    rows = []
    for i, p in enumerate(images, 1):
        try:
            r = stats(p)
            rows.append(r)
            print(f"  [{i}/{len(images)}] {r['name']:40s} "
                  f"{r['size_xyz']:>16s}  sp={r['spacing_xyz']:>18s}  "
                  f"{r['modality_guess']:>8s}")
        except Exception as exc:                                   # noqa: BLE001
            print(f"  [{i}/{len(images)}] {p.name} 读取失败: {exc}")

    # ---- 汇总 ----
    print("\n" + "=" * 78)
    print("按猜测类型汇总")
    by_mod: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_mod[r["modality_guess"]].append(r)
    for mod, rs in sorted(by_mod.items()):
        print(f"  {mod:10s} : {len(rs)} 个")

    # ---- 尺寸/间距一致性 ----
    sizes = {r["size_xyz"] for r in rows}
    spac = {r["spacing_xyz"] for r in rows}
    print("\n几何一致性")
    print(f"  不同尺寸组合数: {len(sizes)}")
    print(f"  不同间距组合数: {len(spac)}")
    if len(sizes) > 1:
        print("  → 尺寸不统一，预处理必须做重采样/裁剪后再训练。")

    # ---- 标签值核对（最重要） ----
    print("\n" + "=" * 78)
    print("🔴 标签值核对（请对照 03_代码/README.md 第 3 节修正）")
    labels = [r for r in rows if r.get("unique_values")]
    for r in labels[:12]:
        print(f"  {r['name']:38s} 值=[{r['unique_values']}]")
        print(f"      体素数: {r.get('label_counts', '')}")
    if len(labels) > 12:
        print(f"  ... 另有 {len(labels)-12} 个，见 CSV")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        cols = ["file", "name", "size_xyz", "spacing_xyz", "dtype",
                "min", "max", "n_unique_sample", "modality_guess",
                "unique_values", "label_counts"]
        with out.open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(f"\nCSV 已写出: {out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
