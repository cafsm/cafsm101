# -*- coding: utf-8 -*-
"""
【重建版】多模型形变场等权平均（集成）。

⚠️ 原件 `06_tmp/ensemble_fields.py` 未随存档保留，本文件按 `run_testset.sh`
   第 118-125 行的调用方式重建：

       python ensemble_fields.py --dirs "a,b,c" --cases pair_001,pair_002 --out <dir>

输入：每个目录下每例一个 CT 网格上的物理位移场（mm），名字为
      `{case}.nii.gz` 或 `{case}.nii`，或去前缀的 `pair_XXX.nii.gz`。
输出：`<out>/<case>.nii.gz`（沿用第一个成员的几何头信息）。

校验：所有成员的 size/spacing/origin/direction 必须完全一致，
      不一致直接报错（几何契约，见 33_导出修复与重出包_20261021.md）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

# Windows 控制台默认 GBK，打印 emoji 会崩；统一转 UTF-8
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

FIELD_EXTS = (".nii.gz", ".nii")


def find_field(d: Path, case: str) -> Path:
    """在目录里找某例的场文件，兼容带/不带 pair_ 前缀。"""
    bare = case[len("pair_"):] if case.startswith("pair_") else case
    cand = [f"{case}{ext}" for ext in FIELD_EXTS] + \
           [f"{bare}{ext}" for ext in FIELD_EXTS]
    hits = [d / c for c in cand if (d / c).exists()]
    if len(hits) > 1:
        raise SystemExit(f"❌ {case}: 多个候选场文件，请清理目录 {d}")
    return hits[0] if hits else None


def same_geometry(a: sitk.Image, b: sitk.Image) -> bool:
    return (a.GetSize() == b.GetSize()
            and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=1e-6)
            and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=1e-4)
            and np.allclose(a.GetDirection(), b.GetDirection(), atol=1e-6))


def main() -> int:
    ap = argparse.ArgumentParser(description="多模型形变场等权平均")
    ap.add_argument("--dirs", required=True, help="逗号分隔的场目录列表")
    ap.add_argument("--cases", required=True, help="逗号分隔的病例名")
    ap.add_argument("--out", required=True)
    ap.add_argument("--check-disp", type=float, default=2500.0,
                    help="平均后位移模长上限(mm)，超出报警（不中止）")
    args = ap.parse_args()

    dirs = [Path(d.strip()) for d in args.dirs.split(",") if d.strip()]
    cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for case in cases:
        fields = []
        for d in dirs:
            p = find_field(d, case)
            if p is None:
                print(f"⚠️ {case}: {d.name} 里没有场文件，跳过该成员", flush=True)
                continue
            fields.append((d.name, sitk.ReadImage(str(p))))
        if not fields:
            print(f"❌ {case}: 没有任何成员，跳过", flush=True)
            continue

        ref_name, ref = fields[0]
        for name, img in fields[1:]:
            if not same_geometry(ref, img):
                print(f"❌ {case}: {name} 与 {ref_name} 几何不一致，中止", flush=True)
                return 2

        arr = np.mean([sitk.GetArrayFromImage(img).astype(np.float64)
                       for _, img in fields], axis=0).astype(np.float32)
        mag = np.linalg.norm(arr, axis=-1)
        if float(mag.max()) > args.check_disp:
            print(f"⚠️ {case}: 平均后最大位移 {mag.max():.1f}mm "
                  f"> {args.check_disp}mm，请人工确认坐标系", flush=True)

        outimg = sitk.GetImageFromArray(arr, isVector=True)
        outimg.CopyInformation(ref)
        dst = out / f"{case}.nii.gz"
        sitk.WriteImage(outimg, str(dst))
        print(f"  {case}: {len(fields)} 个成员 → {dst.name}  "
              f"max|u|={mag.max():.1f}mm", flush=True)

    print(f"✅ 集成完成：{out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
