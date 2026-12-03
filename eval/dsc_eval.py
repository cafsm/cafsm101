# -*- coding: utf-8 -*-
"""
跨模态 CT-MR 配准挑战赛 —— 本地评测脚本（DSC / DSC30 口径的唯一实现）

⚠️ 全组只允许用这一份实现。任何人不要另写一份 DSC 计算。

口径定义
--------
    A = CT 空间下，固定图像(CT) 某器官的标签体素集合
    B = MR 标签经形变场映射到 CT 空间后，该器官的体素集合
    DSC_l     = 2*|A∩B| / (|A|+|B|)              对每个器官
    DSC_case  = 该病例「存在器官」的 DSC 均值        （默认 mean，可切）
    DSC30     = 病例 DSC 升序 → 前 ceil(30%*N) 个 → 均值

形变场约定（见 02_code/README.md 第 4 节）
------------------------------------------
    文件    : NIfTI 矢量图（3 分量）
    几何    : 与 CT 图像完全一致（定义在 CT 网格上）
    单位    : **物理毫米（mm）**（⚠️ 2026-10-11 更正，原文误写「体素」）
              依据：SimpleITK 的 DisplacementFieldTransform **按物理空间**解释位移。
              合成几何判定：02_code/eval/check_field_geometry.py
    方向    : field(p) = MR 中与 CT 体素 p 对应的位置 - p（物理坐标差）
              等价于 warped_MR(p) = MR(p + field(p))
              —— 与 VoxelMorph 的 warp() 方向一致

用法
----
    python dsc_eval.py \
        --pred-dir  ../../05_提交/predictions \
        --ct        ../../02_数据/processed/ct \
        --ct-label  ../../02_数据/processed/ct_label \
        --mr-label  ../../02_数据/processed/mr_label \
        --out       ../../09_临时/dsc_report.csv

    可选：
        --agg {mean,median,min}   病例内多器官聚合方式（默认 mean）
        --cases pair_001,pair_002 只评测指定病例
        --quiet                   只打印汇总
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

# Windows 控制台默认 GBK，强制 UTF-8 输出，避免中文乱码
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# 肝脏 / 脾脏 / 肾脏。若实测标签值不同（如左右肾分开），在此修正。
ORGAN_NAMES = {
    1: "liver",
    2: "spleen",
    3: "kidney",
}

# 几何一致性检查的容差
GEOM_TOL = 1e-4


# --------------------------------------------------------------------------
# IO
# --------------------------------------------------------------------------
def read_image(path: Path) -> sitk.Image:
    if not Path(path).exists():
        raise FileNotFoundError(f"文件不存在: {path}")
    return sitk.ReadImage(str(path))


def geometry(img: sitk.Image) -> tuple:
    """返回 (size, spacing, origin, direction) 用于一致性比对。"""
    return (
        tuple(img.GetSize()),
        tuple(round(v, 6) for v in img.GetSpacing()),
        tuple(round(v, 6) for v in img.GetOrigin()),
        tuple(round(v, 6) for v in img.GetDirection()),
    )


# --------------------------------------------------------------------------
# 核心：把 MR 标签按形变场拉到 CT 空间
# --------------------------------------------------------------------------
def warp_mr_label_to_ct(mr_label: sitk.Image,
                        field: sitk.Image,
                        ct_ref: sitk.Image,
                        case: str = "") -> sitk.Image:
    """
    按 README 第 4 节的约定，把 MR 标签形变到 CT 网格。

    ResampleImageFilter 对输出图（CT 网格）的每个体素 p，
    调用 transform.TransformPoint(p) 求源位置；
    DisplacementFieldTransform 返回 p + field(p)。
    因此 field(p) 必须 = 「MR 中对应位置 - p」，与约定一致。
    """
    # --- 形变场必须是 3 分量矢量图 ---
    if field.GetNumberOfComponentsPerPixel() != 3:
        raise ValueError(
            f"[{case}] 形变场分量数 = {field.GetNumberOfComponentsPerPixel()}，"
            f"应为 3（NIfTI 矢量图）。当前文件可能是个标量图或图像。"
        )

    # --- 形变场几何必须与 CT 一致 ---
    if geometry(field) != geometry(ct_ref):
        raise ValueError(
            f"[{case}] 形变场几何与 CT 不一致！\n"
            f"  形变场: size={field.GetSize()} spacing={field.GetSpacing()}\n"
            f"  CT    : size={ct_ref.GetSize()} spacing={ct_ref.GetSpacing()}\n"
            f"  形变场必须定义在 CT 网格上。"
        )

    dft = sitk.DisplacementFieldTransform(sitk.Cast(field, sitk.sitkVectorFloat64))

    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(ct_ref)
    resampler.SetTransform(dft)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)   # 标签必须最近邻
    resampler.SetDefaultPixelValue(0)
    resampler.SetOutputPixelType(sitk.sitkFloat32)

    return resampler.Execute(sitk.Cast(mr_label, sitk.sitkFloat32))


# --------------------------------------------------------------------------
# 指标
# --------------------------------------------------------------------------
def dice(a: np.ndarray, b: np.ndarray) -> float | None:
    """
    Dice 系数。返回 None 表示未定义（两边都为空，器官不存在）。
    一边为空、另一边非空 → 返回 0.0。
    """
    a = a.astype(bool)
    b = b.astype(bool)
    na, nb = int(a.sum()), int(b.sum())
    if na + nb == 0:
        return None                      # 器官缺失，跳过
    inter = int(np.logical_and(a, b).sum())
    return 2.0 * inter / (na + nb)


def aggregate(values: list[float], how: str) -> float | None:
    if not values:
        return None
    if how == "mean":
        return float(np.mean(values))
    if how == "median":
        return float(np.median(values))
    if how == "min":
        return float(np.min(values))
    raise ValueError(f"未知聚合方式: {how}")


def dsc30(case_scores: list[float], percentile: float = 30.0) -> tuple[float, int]:
    """
    DSC30 = 病例 DSC 升序 → 前 ceil(percentile%*N) 个 → 均值。
    返回 (DSC30, 参与计算的病例数)。
    """
    if not case_scores:
        return float("nan"), 0
    s = sorted(case_scores)                                  # 从低到高
    k = max(1, math.ceil(percentile / 100.0 * len(s)))       # 向上取整
    return float(np.mean(s[:k])), k


# --------------------------------------------------------------------------
# 单病例评测
# --------------------------------------------------------------------------
def evaluate_case(case: str, pred_dir: Path, ct_dir: Path,
                  ct_label_dir: Path, mr_label_dir: Path,
                  agg: str, quiet: bool = False) -> dict:
    ct_path = ct_dir / f"{case}.nii.gz"
    ct_lab_path = ct_label_dir / f"{case}.nii.gz"
    mr_lab_path = mr_label_dir / f"{case}.nii.gz"
    pred_path = pred_dir / f"{case}.nii.gz"

    ct_img = read_image(ct_path)
    ct_lab_img = read_image(ct_lab_path)
    mr_lab_img = read_image(mr_lab_path)
    field_img = read_image(pred_path)

    warped = warp_mr_label_to_ct(mr_lab_img, field_img, ct_img, case=case)

    ct_arr = sitk.GetArrayFromImage(ct_lab_img)
    wp_arr = np.rint(sitk.GetArrayFromImage(warped)).astype(np.int32)

    per_organ = {}
    for value, name in ORGAN_NAMES.items():
        d = dice(ct_arr == value, wp_arr == value)
        per_organ[name] = d

    defined = [d for d in per_organ.values() if d is not None]
    case_dsc = aggregate(defined, agg)

    if not quiet:
        parts = " ".join(
            f"{n}={'--' if d is None else f'{d:.4f}'}"
            for n, d in per_organ.items()
        )
        print(f"  {case:12s} {parts}   -> DSC({agg})="
              f"{'--' if case_dsc is None else f'{case_dsc:.4f}'}")

    return {
        "case": case,
        "dsc": case_dsc,
        **{f"dsc_{n}": d for n, d in per_organ.items()},
        "n_organs": len(defined),
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="跨模态配准挑战赛 本地 DSC/DSC30 评测",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--pred-dir", required=True, help="形变场目录")
    p.add_argument("--ct", required=True, help="CT 图像目录")
    p.add_argument("--ct-label", required=True, help="CT 标签目录")
    p.add_argument("--mr-label", required=True, help="MR 标签目录")
    p.add_argument("--out", default=None, help="结果 CSV 输出路径")
    p.add_argument("--agg", default="mean", choices=["mean", "median", "min"],
                   help="病例内多器官聚合方式")
    p.add_argument("--cases", default=None,
                   help="逗号分隔的病例名，只评测这些；默认取 pred-dir 下全部")
    p.add_argument("--quiet", action="store_true", help="不打印逐病例明细")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    pred_dir = Path(args.pred_dir)
    ct_dir = Path(args.ct)
    ct_label_dir = Path(args.ct_label)
    mr_label_dir = Path(args.mr_label)

    if args.cases:
        cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    else:
        cases = sorted(p.name[:-len(".nii.gz")]
                       for p in pred_dir.glob("*.nii.gz"))
    if not cases:
        print(f"[X] 在 {pred_dir} 下没找到任何 .nii.gz", file=sys.stderr)
        return 1

    print(f"评测 {len(cases)} 例 | 聚合方式 = {args.agg}")
    print("-" * 68)

    rows = []
    for case in cases:
        try:
            rows.append(evaluate_case(case, pred_dir, ct_dir,
                                      ct_label_dir, mr_label_dir,
                                      args.agg, args.quiet))
        except Exception as exc:                       # noqa: BLE001
            print(f"  [!] {case} 评测失败: {exc}", file=sys.stderr)
            rows.append({"case": case, "dsc": None, "n_organs": 0})

    ok = [r for r in rows if r.get("dsc") is not None]
    scores = [r["dsc"] for r in ok]

    print("-" * 68)
    if not scores:
        print("[X] 没有任何病例评测成功")
        return 1

    mean_dsc = float(np.mean(scores))
    d30, k = dsc30(scores)

    print(f"成功评测      : {len(scores)} / {len(cases)}")
    print(f"DSC   (均值)  : {mean_dsc:.4f}")
    print(f"DSC30 (最差{k}例): {d30:.4f}    ← 按升序取前 ceil(30%*{len(scores)})={k} 例")
    if len(scores) < len(cases):
        print(f"[!] 有 {len(cases)-len(scores)} 例失败，未计入统计")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        cols = ["case", "dsc", "dsc_liver", "dsc_spleen", "dsc_kidney", "n_organs"]
        with out.open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow(r)
            w.writerow({})
            w.writerow({"case": "DSC_mean", "dsc": round(mean_dsc, 6)})
            w.writerow({"case": f"DSC30_bottom{k}", "dsc": round(d30, 6)})
        print(f"报告已写出    : {out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
