# -*- coding: utf-8 -*-
"""
重跑阶段 1 全局配准并把**解析变换**存下来（.tfm），用于导出端精确复合。

为什么需要
----------
`prepare_aligned.py` 只把全局变换栅格化成 `rigid_field/`（仅定义在 CT 有限网格上）。
`vm_infer.export_from_flow` 再拿这张有限场与局部形变复合：

    T(p) = rigid_field(p + u_local(p))

一旦 `p + u_local(p)` 跑出 CT 网格，SimpleITK 的 DisplacementFieldTransform
在域外**退回恒等映射**，全局平移/旋转整项丢失。2026-10-21 审查已在合成例
（100mm 全局平移）与真实 025 提交场上复现。

修法：直接保存 `register_global` 返回的解析变换（Euler3D / Affine），导出时用
`T_global(p + u_local(p)) - p`，解析变换全域可算，不存在边界失效。

为什么要"重跑"而不是"读旧文件"
------------------------------
旧流程没有保存 .tfm。只能用同样的代码、同样的 seed、同样的线程数重跑一遍，
再与旧 `rigid_field` 逐体素比对，**差值≈0 才算同一解**，否则说明不可复现、
不能把新变换当作首日包的等价全局项。

用法
----
    python 02_code/models/recover_global_tx.py \
        --root G:/algo_contest/test --aligned 06_tmp/testset_20261020/aligned \
        --out 06_tmp/testset_20261020/global_tx --cases 025,026,...,032
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines.rigid_baseline import (  # noqa: E402
    register_global,
    transform_to_field,
)

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def locate_ct_mr(case_dir: Path) -> tuple[Path, Path]:
    """测试集是 ct.nii / mr.nii；训练集是 img_CT.nii.gz 之类。只认图像，不看标签。"""
    from models.prepare_aligned import classify_file

    fs = {}
    for f in sorted(case_dir.iterdir()):
        if not f.is_file():
            continue
        role = classify_file(f.name)
        if role in ("ct", "mr"):
            fs[role] = f
    if "ct" not in fs or "mr" not in fs:
        raise FileNotFoundError(f"{case_dir} 缺少 CT/MR")
    return fs["ct"], fs["mr"]


def affine_from_transform(tx: sitk.Transform) -> tuple[np.ndarray, np.ndarray]:
    """委托 `common.global_tx`（探测点求解 + 回代校验）。"""
    from common.global_tx import affine_from_transform as _impl
    return _impl(tx)


def compare_fields(a: sitk.Image, b: sitk.Image) -> dict:
    """逐体素比较两个同几何位移场（取模长最大差）。"""
    if a.GetSize() != b.GetSize():
        return {"comparable": False, "reason": "size 不同"}
    A = sitk.GetArrayFromImage(a).astype(np.float64)
    B = sitk.GetArrayFromImage(b).astype(np.float64)
    d = np.linalg.norm(A - B, axis=-1)
    return {
        "comparable": True,
        "max_abs_mm": float(d.max()),
        "mean_abs_mm": float(d.mean()),
        "p99_abs_mm": float(np.percentile(d, 99)),
        "frac_gt_0p1mm": float((d > 0.1).mean()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="原始病例根目录（每个病例一个子目录）")
    ap.add_argument("--aligned", required=True, help="已有 aligned 目录（含 rigid_field，用于比对）")
    ap.add_argument("--out", required=True, help="输出 global_tx 目录")
    ap.add_argument("--cases", default=None)
    ap.add_argument("--threads", type=int, default=1,
                    help="必须与当初生成 rigid_field 时一致（run_testset 用 1）")
    args = ap.parse_args()

    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(args.threads)
    root, aligned, out = Path(args.root), Path(args.aligned), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from common.caseid import norm_pair_case

    cases = ([c.strip() for c in args.cases.split(",")] if args.cases
             else sorted(p.name for p in root.iterdir() if p.is_dir()))

    rows = []
    print(f"{'case':<10}{'mode':>9}{'sec':>7}  {'vs 旧 rigid_field':<28}")
    for c_raw in cases:
        c = norm_pair_case(c_raw)
        ct_p, mr_p = locate_ct_mr(root / c_raw)
        ct = sitk.ReadImage(str(ct_p), sitk.sitkFloat32)
        mr = sitk.ReadImage(str(mr_p), sitk.sitkFloat32)

        t0 = time.time()
        tx, mode = register_global(ct, mr)
        sec = time.time() - t0
        M, b = affine_from_transform(tx)

        sitk.WriteTransform(tx, str(out / f"{c}.tfm"))

        # 一致性：把解析变换重新栅格化，与当初存下的 rigid_field 比
        cmp = {}
        old = aligned / "rigid_field" / f"{c}.nii.gz"
        if old.exists():
            cmp = compare_fields(transform_to_field(tx, ct),
                                 sitk.ReadImage(str(old)))
        else:
            cmp = {"comparable": False, "reason": f"无旧 rigid_field（{old}）"}

        # 参数落盘（便于复核，不依赖读回 .tfm）
        params = {
            "case": c, "mode": mode, "sec": round(sec, 1),
            "transform": tx.GetName(),
            "affine_matrix_rows": M.tolist(),
            "affine_offset": b.tolist(),
            "compare_vs_old_rigid_field": cmp,
        }
        (out / f"{c}.json").write_text(
            json.dumps(params, indent=2), encoding="utf-8")

        rows.append({"case": c, "mode": mode, "sec": round(sec, 1),
                     "max_abs_mm": cmp.get("max_abs_mm"),
                     "p99_abs_mm": cmp.get("p99_abs_mm"),
                     "frac_gt_0p1mm": cmp.get("frac_gt_0p1mm")})
        if not cmp.get("comparable"):
            flag = f"  [X] {cmp.get('reason')}"
        elif cmp["max_abs_mm"] < 1e-3:
            flag = "  OK 一致"
        else:
            flag = f"  [!] 最大差 {cmp['max_abs_mm']:.4f}mm"
        print(f"{c:<10}{mode:>9}{sec:7.1f}  {flag}")

    with open(out / "_global_tx.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["case", "mode", "sec", "max_abs_mm",
                                          "p99_abs_mm", "frac_gt_0p1mm"])
        w.writeheader()
        w.writerows(rows)

    bad = [r for r in rows
           if r["max_abs_mm"] is None or r["max_abs_mm"] >= 1e-3]
    if bad:
        print(f"\n[X] {len(bad)} 例无法复现旧 rigid_field："
              f"{[r['case'] for r in bad]} —— 不能当作等价全局项，需人工判断")
        return 1
    print(f"\n[OK] {len(rows)} 例全部保存解析变换，且与旧 rigid_field 逐体素一致")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
