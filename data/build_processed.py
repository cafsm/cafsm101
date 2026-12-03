# -*- coding: utf-8 -*-
"""
数据管线：把 01_data/train 的原始数据整理成统一格式（统一编码 + 统一命名）。

契约（02_code/README.md 第 1 节）要求 data/processed 由数据管线统一产出，
但此前项目里缺这个脚本。补齐。

产出（01_data/processed/）
--------------------------
    ct/{case}.nii.gz        CT 图像（保持原始几何）
    mr/{case}.nii.gz        MR 图像（保持原始几何）
    ct_label/{case}.nii.gz  CT 标签（统一编码：0背景 1肝 2脾 3肾）
    mr_label/{case}.nii.gz  MR 标签（统一编码）

命名     : 契约规定 pair_001 … pair_024（保留官方编号便于对照）
几何     : 标签图像 CopyInformation 到对应 CT / MR，保证逐体素对齐
编码     : 统一走 data.label_map.remap_labels（两个子集编码相反，必须重映射）

用法
----
    python 02_code/data/build_processed.py \
        --src G:/algo_contest/01_data/train \
        --dst G:/algo_contest/01_data/processed
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from baselines.rigid_baseline import load_label_canonical, locate  # noqa: E402

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def write_label(arr: np.ndarray, ref: sitk.Image, path: Path) -> None:
    """把统一编码的标签数组按 ref 的几何写出（uint8）。"""
    img = sitk.GetImageFromArray(arr.astype(np.uint8))
    img.CopyInformation(ref)
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(img, str(path))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="原始数据根（含 001…024 病例目录）")
    ap.add_argument("--dst", required=True, help="processed 输出根")
    ap.add_argument("--cases", default=None, help="逗号分隔，默认全部")
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    cases = (sorted(c.strip().zfill(3) for c in args.cases.split(","))
             if args.cases else sorted(p.name for p in src.iterdir() if p.is_dir()))

    print(f"数据管线 | {len(cases)} 例 | {src} -> {dst}")
    print("-" * 70)
    ok = 0
    for case in cases:
        try:
            fs = locate(src / case)
            ct = sitk.ReadImage(str(fs["ct"]))
            mr = sitk.ReadImage(str(fs["mr"]))
            ct_lab = load_label_canonical(fs["ct_label"], case)
            mr_lab = load_label_canonical(fs["mr_label"], case)

            name = f"pair_{case}"
            (dst / "ct").mkdir(parents=True, exist_ok=True)
            (dst / "mr").mkdir(parents=True, exist_ok=True)
            sitk.WriteImage(ct, str(dst / "ct" / f"{name}.nii.gz"))
            sitk.WriteImage(mr, str(dst / "mr" / f"{name}.nii.gz"))
            write_label(ct_lab, ct, dst / "ct_label" / f"{name}.nii.gz")
            write_label(mr_lab, mr, dst / "mr_label" / f"{name}.nii.gz")

            organs = {int(v): int((ct_lab == v).sum()) for v in (1, 2, 3)}
            print(f"  {name}  CT{ct.GetSize()} MR{mr.GetSize()}  "
                  f"CT器官体素={organs}  OK")
            ok += 1
        except Exception as exc:                                          # noqa: BLE001
            print(f"  {case}  失败: {type(exc).__name__}: {str(exc)[:70]}")

    print("-" * 70)
    print(f"完成 {ok}/{len(cases)} 例 -> {dst}")
    return 0 if ok == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
