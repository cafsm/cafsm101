# -*- coding: utf-8 -*-
"""
经典配准基线 —— 两阶段精配准（方案 A 的第二步）

    阶段 1：刚性 / 仿射全局对齐      （复用 rigid_baseline.register_rigid）
    阶段 2：B 样条局部形变精配准     （本文件新增）

为什么需要阶段 2
----------------
刚性只能对齐整体位置和朝向，对齐不了器官之间的相对形变。实测（R-001）：

    脾脏是共性短板：024 脾 DSC 0.1480、023 脾 0.3386
    018 刚体未收敛（DSC 0.1825，耗时 22.5s）

脾、肾这类小器官需要**局部**自由度才能拽到位 —— 这正是 B 样条的作用。

工程要点
--------
1. **降采样加速**：C 组 CT 是 512×512，全分辨率直接上 B 样条极慢。
   B 样条变换定义在**物理空间**，故可在粗网格上求变换、直接作用于全分辨率图像。
2. **单位**：形变场按 code/README.md 第 4 节输出**物理 mm** 位移
   （2026-10-09 修正，见 report/03_运行日志.md R-002），不是体素。
3. **DSC 口径**：一律调用 code/eval/dsc_eval.py，不自行实现。

用法
----
    python code/baselines/bspline_refine.py \
        --root "G:/algo_contest/01_data/train" \
        --cases 017 --coarse 3.0 --mesh 6 \
        --save-fields tmp/bspline_fields \
        --out tmp/bspline_report.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from baselines.rigid_baseline import (  # noqa: E402
    load_label_canonical, locate, register_global,
)
from data.label_map import CANONICAL  # noqa: E402
from eval.dsc_eval import dice, dsc30, warp_mr_label_to_ct  # noqa: E402

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ORGANS = [1, 2, 3]          # 统一编码下的 肝 / 脾 / 肾


# --------------------------------------------------------------------------
# 图像工具
# --------------------------------------------------------------------------
def downsample(img: sitk.Image, coarse_mm: float, is_label: bool = False):
    """按物理间距降采样（不放大原有 spacing）。"""
    sp = img.GetSpacing()
    sz = img.GetSize()
    new_sp = tuple(float(max(s, coarse_mm)) for s in sp)
    new_sz = tuple(int(math.ceil(sz[i] * sp[i] / new_sp[i])) for i in range(3))

    rf = sitk.ResampleImageFilter()
    rf.SetOutputSpacing(new_sp)
    rf.SetSize(new_sz)
    rf.SetOutputOrigin(img.GetOrigin())
    rf.SetOutputDirection(img.GetDirection())
    rf.SetDefaultPixelValue(0.0)
    rf.SetOutputPixelType(sitk.sitkFloat32)
    rf.SetInterpolator(sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear)
    return rf.Execute(img)


def resample_to_ref(moving: sitk.Image, ref: sitk.Image,
                    transform: sitk.Transform) -> sitk.Image:
    """把 moving 按 transform 重采样到 ref 网格上。"""
    rf = sitk.ResampleImageFilter()
    rf.SetReferenceImage(ref)
    rf.SetTransform(transform)
    rf.SetInterpolator(sitk.sitkLinear)
    rf.SetDefaultPixelValue(0.0)
    rf.SetOutputPixelType(sitk.sitkFloat32)
    return rf.Execute(moving)


def transform_to_field(tx: sitk.Transform, ref: sitk.Image) -> sitk.Image:
    """
    把变换离散成 ref 网格上的形变场（3 分量，**物理 mm** 位移）。

    注：SimpleITK 2.5 的 `TransformToDisplacementFieldFilter` **没有 `SetTransform`**，
    必须用函数式接口；且其第 3 个参数是 **size 向量**（不是参考图像），
    签名：TransformToDisplacementField(tx, pixelType, size, origin, spacing, direction)。
    这里传入 ref 的完整几何，使输出网格与 CT 完全一致。
    输出为物理空间位移，与 dsc_eval 的 DisplacementFieldTransform 口径一致（R-002）。
    """
    return sitk.TransformToDisplacementField(
        tx,
        sitk.sitkVectorFloat32,
        ref.GetSize(),
        ref.GetOrigin(),
        ref.GetSpacing(),
        ref.GetDirection(),
    )


# --------------------------------------------------------------------------
# 阶段 2：B 样条
# --------------------------------------------------------------------------
def body_mask(img: sitk.Image) -> sitk.Image:
    """
    生成身体前景 mask（排除空气/背景）。

    为什么必须有它（2026-10-09 实测）：B 样条在空气区域没有信息，
    MI 的梯度是噪声，会把控制点带偏（实测位移飙到 400+mm），
    进而通过控制点网格污染器官区域 —— DSC 从 0.607 崩到 0.037。
    限制 metric 只在身体内计算即可解决。
    """
    mask = sitk.OtsuThreshold(img, 0, 1, 200)
    mask = sitk.BinaryMorphologicalClosing(mask, [5] * 3, sitk.sitkBall)
    return sitk.Cast(mask, sitk.sitkUInt8)


def register_bspline(fixed: sitk.Image, moving: sitk.Image,
                     mesh=8, seed: int = 42,
                     learning_rate: float = 1.0) -> sitk.Transform:
    """
    在（已粗略对齐的）fixed / moving 之间做多分辨率 B 样条配准。

    fixed = CT（或 CT 的粗网格），moving = 已由刚性对齐的 MR。
    mesh 可为 int（各向同）或 (mx,my,mz) 序列（各向异性）。

    ⚠️ 为什么需要各向异性 mesh：C 组 CT 的 x/y 间距约 0.7–1.2mm，
    而 z 间距高达 5mm。coarse 网格按 max(spacing, 3mm) 降采样后，
    z 向间距仍为 5mm → 若 mesh 各向同，z 向控制点间距会达数十毫米，
    **B 样条在 z 方向失去表达能力**（实测 024 的脾脏在 z 向偏 44mm 却拉不回来）。
    """
    mesh_size = [mesh] * 3 if isinstance(mesh, int) else [int(m) for m in mesh]
    tx0 = sitk.BSplineTransformInitializer(fixed, mesh_size)

    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    R.SetMetricSamplingStrategy(R.RANDOM)
    # 采样率压低：B 样条参数多，采样率高时内存会爆（实测 mesh=20 + 0.05 → 19GB）
    R.SetMetricSamplingPercentage(0.02, seed=seed)
    R.SetInterpolator(sitk.sitkLinear)
    # 只在身体内算 metric（关键：排除空气噪声，否则控制点会被带飞）
    # fixed(CT)：Otsu 阈值；moving(MR 重采样图)：背景填充为 0，故「非零即身体」。
    R.SetMetricFixedMask(body_mask(fixed))
    R.SetMetricMovingMask(sitk.Cast(moving > 0, sitk.sitkUInt8))
    # 优化器：**必须用支持物理尺度归一化的梯度下降**。
    # LBFGSB 不支持 SetOptimizerScalesFromPhysicalShift；B 样条各控制点的梯度
    # 物理尺度差异极大，无 scales 时优化会发散（实测位移飙到数百 mm、DSC 归零）。
    R.SetOptimizerAsRegularStepGradientDescent(
        learningRate=learning_rate,
        minStep=1e-4,
        numberOfIterations=200,
        relaxationFactor=0.5,
    )
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel([4, 2, 1])
    R.SetSmoothingSigmasPerLevel([2, 1, 0])
    R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    R.SetInitialTransform(tx0, inPlace=False)
    return R.Execute(fixed, moving)


# --------------------------------------------------------------------------
# 单病例
# --------------------------------------------------------------------------
def run_case(case: str, root: Path, out_dir: Path | None,
             coarse_mm: float, mesh, seed: int,
             learning_rate: float = 1.0) -> dict:
    fs = locate(root / case)
    ct = sitk.ReadImage(str(fs["ct"]), sitk.sitkFloat32)
    mr = sitk.ReadImage(str(fs["mr"]), sitk.sitkFloat32)
    ct_lab = load_label_canonical(fs["ct_label"], case)
    mr_lab = load_label_canonical(fs["mr_label"], case)

    # --- 阶段 1：全局对齐（刚体优先，未收敛才退到仿射，见 register_global） ---
    t0 = time.time()
    tx_rigid, gmode = register_global(ct, mr)
    sec_rigid = time.time() - t0

    # --- 阶段 2：B 样条（粗网格上求解） ---
    ct_c = downsample(ct, coarse_mm)
    mr_c = resample_to_ref(mr, ct_c, tx_rigid)          # 刚性对齐后的 MR（粗网格）

    t1 = time.time()
    tx_bs = register_bspline(ct_c, mr_c, mesh, seed, learning_rate)
    sec_bs = time.time() - t1

    # --- 复合：T(p) = tx_rigid(tx_bs(p)) ---
    # 含义：先在 CT 空间内做 B 样条微调，再由刚性变换映射到 MR 空间。
    # 为什么必须是这个顺序：B 样条定义在 CT 空间（coarse CT 的变换域），
    #   若先做刚性，点已进入 MR 空间 → 落在 B 样条域外 → BSplineTransform
    #   对域外点直接返回原值 → B 样条被完全忽略（实测 DSC 与纯刚性逐位相同）。
    # ⚠️ ITK CompositeTransform：**后添加的变换先作用**
    #    （实测 Add(平移+10) 再 Add(绕z转90°) 时 T(1,0,0)=(10,1,0)，即先转后移）。
    #    ⇒ 要让 tx_bs「先作用」，必须「先 Add 刚性、后 Add 样条」。
    comp = sitk.CompositeTransform(ct.GetDimension())
    comp.AddTransform(tx_rigid)   # 后作用
    comp.AddTransform(tx_bs)      # 先作用

    field = transform_to_field(comp, ct)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        # 统一命名 pair_{case}，与 processed 数据、dsc_eval CLI 保持一致
        name = case if case.startswith("pair_") else f"pair_{case}"
        sitk.WriteImage(field, str(out_dir / f"{name}.nii.gz"))

    # --- 评测：唯一口径实现 dsc_eval ---
    mr_lab_img = sitk.GetImageFromArray(mr_lab.astype(np.float32))
    mr_lab_img.CopyInformation(mr)
    warped = np.rint(sitk.GetArrayFromImage(
        warp_mr_label_to_ct(mr_lab_img, field, ct, case))).astype(np.int32)

    row = {"case": case, "mode": gmode,
           "sec_rigid": round(sec_rigid, 1),
           "sec_bspline": round(sec_bs, 1)}
    per = {}
    for v in ORGANS:
        d = dice(ct_lab == v, warped == v)
        per[CANONICAL[v]] = d
        row[f"dsc_{CANONICAL[v]}"] = None if d is None else round(d, 4)
    defined = [d for d in per.values() if d is not None]
    row["dsc"] = round(float(np.mean(defined)), 4) if defined else None
    return row


# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--cases", default=None, help="逗号分隔，默认全部")
    ap.add_argument("--coarse", type=float, default=3.0,
                    help="B 样条求解用的粗网格间距（mm）")
    ap.add_argument("--mesh", type=int, default=8,
                    help="B 样条每方向控制点数（过大内存会爆，建议 ≤12）")
    ap.add_argument("--mesh-z", type=int, default=0,
                    help="z 方向单独指定控制点数（CT 层间距大时需加密）；0=与 --mesh 相同")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=1.0,
                    help="B样条梯度下降学习率；越小位移越保守（保护小器官）")
    ap.add_argument("--save-fields", default=None, help="形变场输出目录")
    ap.add_argument("--out", default=None, help="CSV 报告路径")
    args = ap.parse_args()

    root = Path(args.root)
    cases = (sorted(c.strip().zfill(3) for c in args.cases.split(","))
             if args.cases else sorted(p.name for p in root.iterdir() if p.is_dir()))
    out_dir = Path(args.save_fields) if args.save_fields else None
    mesh_spec = [args.mesh, args.mesh, args.mesh_z or args.mesh]

    print(f"两阶段精配准 | {len(cases)} 例 | coarse={args.coarse}mm "
          f"mesh={mesh_spec} | 固定=CT 浮动=MR")
    print("-" * 84)
    print(f"{'病例':<7}{'dsc':>8}{'肝':>9}{'脾':>9}{'肾':>9}"
          f"{'刚性s':>9}{'形变s':>9}")

    rows = []
    for case in cases:
        try:
            r = run_case(case, root, out_dir, args.coarse, mesh_spec,
                         args.seed, args.lr)
            rows.append(r)

            def f(k, _r=r):                                                # noqa: E306
                return "  --  " if _r.get(k) is None else f"{_r[k]:.4f}"

            print(f"{case:<7}{f('dsc'):>8}"
                  f"{f('dsc_liver'):>9}{f('dsc_spleen'):>9}{f('dsc_kidney'):>9}"
                  f"{r['sec_rigid']:>9}{r['sec_bspline']:>9}")
        except Exception as exc:                                          # noqa: BLE001
            print(f"{case:<7}  失败: {type(exc).__name__}: {str(exc)[:60]}")

    ok = [r["dsc"] for r in rows if r.get("dsc") is not None]
    if ok:
        s = sorted(ok)
        k = max(1, math.ceil(0.3 * len(s)))
        print("-" * 84)
        print(f"完成 {len(ok)}/{len(cases)} 例")
        print(f"平均 DSC        : {np.mean(ok):.4f}")
        print(f"DSC30(最差{k}例): {np.mean(s[:k]):.4f}")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        cols = ["case", "mode", "dsc", "dsc_liver", "dsc_spleen", "dsc_kidney",
                "sec_rigid", "sec_bspline"]
        with out.open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(f"报告: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
