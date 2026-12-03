# -*- coding: utf-8 -*-
"""
准备深度学习所需的「全局对齐后」数据缓存。

为什么需要这一步
----------------
测试集与子集 C(017-024) 同源，CT 与 MR **初始错位 220-740 mm，不在同一坐标系**。
形变网络只能表达局部形变，直接端到端必得 DSC≈0。统一流程：

    阶段 1（经典）: 刚性/仿射全局对齐  →  CT 与 MR 落在同一坐标系
    阶段 2（深度学习）: 形变网络精修     ← 本脚本为它准备输入

产出（`01_data/aligned/`，全部为 CT 原始网格）
---------------------------------------------
    ct/{case}.nii.gz           CT 图像（参考网格，float32）
    mr/{case}.nii.gz           MR 经全局对齐后重采样到 CT 网格
    ct_label/{case}.nii.gz     CT 标签（统一编码 0/1/2/3，uint8）  ← 有标签才产出
    mr_label/{case}.nii.gz     MR 标签经同一变换重采样到 CT 网格    ← 有标签才产出
    rigid_field/{case}.nii.gz  阶段 1 形变场（物理 mm，便于复核/回退）
    _meta.csv                  每例的全局配准模式、耗时、是否有标签

🔴 标签是可选的
---------------
全局配准只用图像（`register_global(ct, mr)`），标签仅作为**附属产物**写出。
测试集没有标签，因此本脚本**不再要求标签存在**（旧版 `locate()` 缺标签即抛错，
等于把「必须有标签」错误地写进了图像预处理）。

用法
----
    python 02_code/models/prepare_aligned.py --root 01_data/train --out 01_data/aligned
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines.rigid_baseline import (  # noqa: E402
    load_label_canonical,
    register_global,
    transform_to_field,
)

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def resample_to(moving: sitk.Image, ref: sitk.Image, tx,
                interp=sitk.sitkLinear, default: float = 0.0) -> sitk.Image:
    rf = sitk.ResampleImageFilter()
    rf.SetReferenceImage(ref)
    rf.SetTransform(tx)
    rf.SetInterpolator(interp)
    rf.SetDefaultPixelValue(default)
    rf.SetOutputPixelType(sitk.sitkFloat32)
    return rf.Execute(moving)


_NII_SUFFIXES = (".nii.gz", ".nii")


def classify_file(fname: str) -> str | None:
    """
    把文件名归到 ct / mr / ct_label / mr_label 之一，认不出返回 None。

    为什么按「去掉扩展名后的词元」判断而不是逐个 endswith：
    旧写法只认 `*_ct.nii` 与 `img*ct.nii.gz`，遇到**官方测试集常见的
    `test_01_ct.nii.gz`**（下划线前缀 + 压缩后缀）会直接漏掉 —— 这是
    2026-10-15 审查指出的 P0 缺口（prepare_aligned 只识别未压缩的 *_ct.nii）。

    规则：先剥 .nii.gz / .nii，再按 `_` `-` 切词；
    含 label 或 seg 前缀 → 标签；词元里有 ct/mr → 对应模态。
    """
    n = fname.lower()
    for suf in _NII_SUFFIXES:
        if n.endswith(suf):
            stem = n[: -len(suf)]
            break
    else:
        return None

    is_label = stem.startswith("seg") or "label" in stem
    toks = [t for t in re.split(r"[_\-.]", stem) if t]
    if "ct" in toks:
        mod = "ct"
    elif "mr" in toks:
        mod = "mr"
    else:
        return None
    return f"{mod}_label" if is_label else mod


def locate_images(case_dir: Path) -> dict:
    """
    只要求 **CT / MR 图像**；标签为可选。兼容 `img*/seg*` 与 `*_ct/_mr` 两类命名，
    压缩(.nii.gz)与未压缩(.nii)均可。

    为什么不再用 rigid_baseline.locate()：它会因缺标签直接抛错，
    等于把「必须有标签」写死在图像预处理里 —— 测试集没有标签就崩。

    🔴 同一角色出现多个候选时**报歧义**，不按遍历顺序静默覆盖
    （旧行为会让 `test_01_ct.nii` 与 `test_01_ct.nii.gz` 谁后读到用谁）。
    """
    out: dict[str, Path] = {}
    dup: dict[str, list[str]] = {}
    for f in sorted(case_dir.iterdir()):
        if not f.is_file():
            continue
        n = f.name.lower()
        if "(1)" in n:
            continue
        role = classify_file(f.name)
        if role is None:
            continue
        if role in out:
            dup.setdefault(role, [out[role].name]).append(f.name)
            continue
        out[role] = f
    if dup:
        detail = "；".join(f"{k}: {v}" for k, v in dup.items())
        raise ValueError(
            f"{case_dir.name} 存在歧义：多个同角色候选文件，拒绝按顺序覆盖 —— {detail}")
    missing = {"ct", "mr"} - set(out)
    if missing:
        raise FileNotFoundError(f"{case_dir.name} 缺少图像 {sorted(missing)}（标签可缺）")
    return out


def run_case(case_raw: str, root: Path, out: Path) -> dict:
    """case_raw 为原始目录名（如 '001'）；输出统一命名为 pair_001（见 common/caseid.py）。"""
    from common.caseid import norm_case_id, norm_pair_case
    case = norm_pair_case(case_raw)
    raw = norm_case_id(case_raw)
    fs = locate_images(root / raw)
    ct = sitk.ReadImage(str(fs["ct"]), sitk.sitkFloat32)
    mr = sitk.ReadImage(str(fs["mr"]), sitk.sitkFloat32)

    # 图像路径完全不依赖标签
    t0 = time.time()
    tx, mode = register_global(ct, mr)
    sec = time.time() - t0

    mr_al = resample_to(mr, ct, tx, sitk.sitkLinear, 0.0)

    for sub in ("ct", "mr", "ct_label", "mr_label", "rigid_field", "global_tx"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    sitk.WriteImage(ct, str(out / "ct" / f"{case}.nii.gz"))
    sitk.WriteImage(mr_al, str(out / "mr" / f"{case}.nii.gz"))
    sitk.WriteImage(transform_to_field(tx, ct),
                    str(out / "rigid_field" / f"{case}.nii.gz"))

    # 🔴 2026-10-21：同时保存**解析**全局变换（q = M p + b）。
    #    只存 rigid_field 会让导出端在 CT 域外丢掉全局项（详见 common/global_tx.py）。
    from common.global_tx import save_global_tx  # noqa: PLC0415
    save_global_tx(tx, out / "global_tx", case, mode=mode)

    # 标签：存在才写（可选附属输入）
    has_label = "ct_label" in fs and "mr_label" in fs
    if has_label:
        ct_lab = load_label_canonical(fs["ct_label"], case)
        mr_lab = load_label_canonical(fs["mr_label"], case)
        mr_lab_img = sitk.GetImageFromArray(mr_lab.astype(np.float32))
        mr_lab_img.CopyInformation(mr)
        mr_lab_al = sitk.Cast(sitk.Round(resample_to(mr_lab_img, ct, tx,
                                                     sitk.sitkNearestNeighbor, 0.0)),
                              sitk.sitkUInt8)
        ct_lab_img = sitk.GetImageFromArray(ct_lab.astype(np.float32))
        ct_lab_img.CopyInformation(ct)
        ct_lab_img = sitk.Cast(sitk.Round(ct_lab_img), sitk.sitkUInt8)
        sitk.WriteImage(ct_lab_img, str(out / "ct_label" / f"{case}.nii.gz"))
        sitk.WriteImage(mr_lab_al, str(out / "mr_label" / f"{case}.nii.gz"))

    return {"case": case, "mode": mode, "sec": round(sec, 1),
            "has_label": has_label,
            "size": "x".join(str(s) for s in ct.GetSize())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default=None)
    ap.add_argument("--threads", type=int, default=1,
                    help="ITK 计算线程数。默认 1 = 完全可复现；"
                         ">1 时 Mattes 互信息的浮点归约顺序不确定，"
                         "同一输入重跑会得到细微不同的结果（实测 ±1e-6，"
                         "但足以让重采样后的 MR 逐字节不同）。")
    args = ap.parse_args()

    if args.threads > 0:
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(args.threads)

    root, out = Path(args.root), Path(args.out)
    if args.cases:
        cases = [c.strip() for c in args.cases.split(",")]
    else:
        cases = sorted(p.name for p in root.iterdir() if p.is_dir())

    rows = []
    for c in cases:
        r = run_case(c, root, out)
        rows.append(r)
        print(f"  {c}  模式={r['mode']:6s}  {r['sec']:5.1f}s  "
              f"标签={'有' if r['has_label'] else '无'}  网格={r['size']}", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "_meta.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["case", "mode", "sec", "has_label", "size"])
        w.writeheader()
        w.writerows(rows)

    print(f"\n完成 {len(rows)} 例 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
