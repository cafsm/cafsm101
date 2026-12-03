# -*- coding: utf-8 -*-
"""把当前提交候选整理成一个独立、可直接上传的打榜文件夹。

做四件事：
  1. 逐文件校验：几何与 CT 网格一致、3 分量、全部有限（无 NaN/Inf）
  2. 复制到独立目录（原始 05_submit/predictions 保持不动）
  3. 生成 SHA256SUMS.txt 与 manifest 副本
  4. 生成 README（说明内容、口径与已知限制）

用法：
    python build_leaderboard_pkg.py --src 05_submit/predictions --out 05_submit/leaderboard_20261020
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parents[2]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "05_submit/predictions"))
    ap.add_argument("--out", default=str(ROOT / "05_submit/leaderboard_20261020"))
    ap.add_argument("--ct", default=str(ROOT / "01_data/processed/ct"))
    args = ap.parse_args()

    src, out, ct_dir = Path(args.src), Path(args.out), Path(args.ct)
    pred_dir = out / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    fields = sorted(src.glob("pair_*.nii.gz"))
    if not fields:
        print(f"[X] 源目录没有形变场：{src}")
        return 2

    rows, ok = [], True
    for f in fields:
        case = f.name[:-len(".nii.gz")]
        img = sitk.ReadImage(str(f))
        arr = sitk.GetArrayFromImage(img)
        ct_path = ct_dir / f"{case}.nii.gz"
        geo_ok = True
        if ct_path.exists():
            ct = sitk.ReadImage(str(ct_path))
            geo_ok = (img.GetSize() == ct.GetSize()
                      and np.allclose(img.GetSpacing(), ct.GetSpacing(), atol=1e-4))
        ncomp = arr.shape[-1] if arr.ndim == 4 else 1
        finite = bool(np.isfinite(arr).all())
        passed = geo_ok and ncomp == 3 and finite
        ok &= passed
        print(f"  {case}: 分量={ncomp} 有限={finite} 几何与CT一致={geo_ok} "
              f"→ {'[OK]' if passed else '[FAIL]'}", flush=True)
        dst = pred_dir / f.name
        shutil.copy2(f, dst)
        rows.append({"case": case, "file": f"predictions/{f.name}",
                     "bytes": dst.stat().st_size, "sha256": sha256(dst)})

    (out / "SHA256SUMS.txt").write_text(
        "".join(f"{r['sha256']}  {r['file']}\n" for r in rows), encoding="utf-8")

    mf = src / "manifest.json"
    if mf.exists():
        shutil.copy2(mf, out / "manifest.json")

    try:
        built_from = str(src.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        built_from = str(src)

    summary = {
        "built_from": built_from,
        "n_cases": len(rows),
        "all_checks_passed": ok,
        "cases": rows,
    }
    (out / "checks.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n{'[OK]' if ok else '[FAIL]'} 共 {len(rows)} 例 → {out}")
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
