# -*- coding: utf-8 -*-
"""按官方《测试集提交规范》打包 submission.zip。

结构：
    submission.zip
    └── submission/
        ├── 025/displacement_field.nii.gz
        ├── ...
        └── 032/displacement_field.nii.gz

校验（任一不通过即拒绝出包）：
  1. 8 个病例齐全，目录名与测试集一致
  2. 每个子目录仅一个 displacement_field.nii.gz
  3. 3 分量、float32/float64、全部有限值
  4. size/spacing/origin/direction 与**原始** ct.nii 完全一致
  5. zip ≤ 4 GB
"""
from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fields", required=True, help="形变场目录（pair_<case>.nii.gz）")
    ap.add_argument("--test-root", required=True, help="官方测试集根目录（含 025/ct.nii …）")
    ap.add_argument("--cases", required=True, help="逗号分隔：025,026,…")
    ap.add_argument("--out", required=True, help="输出目录（将生成 submission/ 与 submission.zip）")
    args = ap.parse_args()

    fields, test_root, out = Path(args.fields), Path(args.test_root), Path(args.out)
    cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    sub = out / "submission"
    if sub.exists():
        shutil.rmtree(sub)
    sub.mkdir(parents=True)

    ok = True
    for c in cases:
        src = fields / f"pair_{c}.nii.gz"
        if not src.exists():
            print(f"[X] 缺少形变场：{src}")
            ok = False
            continue
        ct_path = test_root / c / "ct.nii"
        if not ct_path.exists():
            print(f"[X] 缺少原始 CT：{ct_path}")
            ok = False
            continue

        fld = sitk.ReadImage(str(src))
        ct = sitk.ReadImage(str(ct_path))
        arr = sitk.GetArrayFromImage(fld)
        ncomp = arr.shape[-1] if arr.ndim == 4 else 1
        finite = bool(np.isfinite(arr).all())
        dtype_ok = arr.dtype in (np.float32, np.float64)
        geo_ok = (fld.GetSize() == ct.GetSize()
                  and np.allclose(fld.GetSpacing(), ct.GetSpacing(), atol=1e-6)
                  and np.allclose(fld.GetOrigin(), ct.GetOrigin(), atol=1e-4)
                  and np.allclose(fld.GetDirection(), ct.GetDirection(), atol=1e-6))
        good = (ncomp == 3) and finite and dtype_ok and geo_ok
        ok &= good
        print(f"  {c}: 分量={ncomp} dtype={arr.dtype} 有限={finite} 几何={geo_ok} "
              f"→ {'[OK]' if good else '[FAIL]'}", flush=True)
        if good:
            d = sub / c
            d.mkdir()
            shutil.copy2(src, d / "displacement_field.nii.gz")

    if not ok:
        print("[X] 校验未通过，不出包")
        return 2

    # 结构复核：每个子目录只能有一个文件
    for d in sorted(sub.iterdir()):
        files = [p.name for p in d.iterdir()]
        if files != ["displacement_field.nii.gz"]:
            print(f"[X] {d.name} 内容不合规：{files}")
            return 3

    zpath = out / "submission.zip"
    if zpath.exists():
        zpath.unlink()
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_STORED) as z:
        z.write(sub, arcname="submission")
        for d in sorted(sub.iterdir()):
            z.write(d, arcname=f"submission/{d.name}")
            z.write(d / "displacement_field.nii.gz",
                    arcname=f"submission/{d.name}/displacement_field.nii.gz")

    size_gb = zpath.stat().st_size / (1024 ** 3)
    print(f"\n[OK] 出包：{zpath}  {size_gb:.2f} GB  ({len(cases)} 例)")
    if size_gb > 4.0:
        print("[X] 超过 4 GB 上限")
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
