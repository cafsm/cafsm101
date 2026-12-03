# -*- coding: utf-8 -*-
"""
经典配准基线 —— 刚性预对齐（方案 A 的第一步）

为什么必须先做这一步
--------------------
实测（见 report/01_数据集实测报告.md）：

    子集 A (001–008)、B (009–016)：CT 与 MR 已基本对齐，肝质心相差 0–13 mm
    子集 C (017–024)：CT 与 MR **相差 220–740 mm，根本不在同一坐标系**

在 017–024 这类数据上直接跑形变配准网络 → **DSC = 0**，因为初始错位远超
形变场的表达能力。必须先做全局刚性/仿射对齐。

实测效果（质心初始化 + 刚性互信息，SimpleITK）：

    017  0.000 → 0.666      020  0.000 → 0.894
    019  0.000 → 0.790      022  0.000 → 0.832
    024  0.000 → 0.774

**测试集是「主办方自采集」，与 017–024 同源 → 几乎肯定同样需要这一步。**

用法
----
    python code/baselines/rigid_baseline.py --root "G:/algo_contest/01_data/train" \
        --out tmp/rigid_report.csv [--save-fields tmp/rigid_fields] [--cases 017,020]

输出
----
    - 每个病例的各器官 DSC 与病例 DSC（标签已重映射到统一编码）
    - 可选：把刚性变换转成的形变场存成 NIfTI（CT 网格，3 分量，物理 mm 单位）
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.label_map import CANONICAL, remap_labels, subset_of  # noqa: E402

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ORGANS = [1, 2, 3]          # 统一编码下的 肝 / 脾 / 肾


# --------------------------------------------------------------------------
def locate(case_dir: Path) -> dict:
    """在病例目录里定位 CT / MR / CT标签 / MR标签，兼容两种命名。"""
    out: dict[str, Path] = {}
    for f in case_dir.iterdir():
        n = f.name.lower()
        if "(1)" in n:
            continue
        if n.startswith("img") and n.endswith("ct.nii.gz"):
            out["ct"] = f
        elif n.startswith("img") and n.endswith("mr.nii.gz"):
            out["mr"] = f
        elif n.startswith("seg") and "ct" in n:
            out["ct_label"] = f
        elif n.startswith("seg") and "mr" in n:
            out["mr_label"] = f
        elif n.endswith("_ct.nii"):
            out["ct"] = f
        elif n.endswith("_mr.nii"):
            out["mr"] = f
        elif n.endswith("_ct-label.nii"):
            out["ct_label"] = f
        elif n.endswith("_mr-label.nii"):
            out["mr_label"] = f
    missing = {"ct", "mr", "ct_label", "mr_label"} - set(out)
    if missing:
        raise FileNotFoundError(f"{case_dir.name} 缺少 {sorted(missing)}")
    return out


def load_label_canonical(path: Path, case: str) -> np.ndarray:
    """读标签并重映射到项目统一编码。"""
    raw = sitk.GetArrayFromImage(sitk.ReadImage(str(path)))
    return remap_labels(raw, subset_of(case))


def dice(a: np.ndarray, b: np.ndarray) -> float | None:
    a = a.astype(bool); b = b.astype(bool)
    if a.sum() + b.sum() == 0:
        return None
    return float(2 * np.logical_and(a, b).sum() / (a.sum() + b.sum()))


def _run_global(fixed: sitk.Image, moving: sitk.Image, affine: bool,
                seed: int = 42):
    """跑一次全局配准，返回 (变换, metric, 停止原因)。"""
    tx0 = sitk.CenteredTransformInitializer(
        fixed, moving,
        sitk.AffineTransform(fixed.GetDimension()) if affine
        else sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.GEOMETRY,
    )

    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    R.SetMetricSamplingStrategy(R.RANDOM)
    R.SetMetricSamplingPercentage(0.10, seed=seed)
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsRegularStepGradientDescent(
        learningRate=2.0, minStep=1e-4, numberOfIterations=300)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel([4, 2, 1])
    R.SetSmoothingSigmasPerLevel([2, 1, 0])
    R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    R.SetInitialTransform(tx0, inPlace=False)
    tx = R.Execute(fixed, moving)
    return tx, float(R.GetMetricValue()), R.GetOptimizerStopConditionDescription()


def register_rigid(fixed: sitk.Image, moving: sitk.Image,
                   with_affine: bool = False) -> sitk.Transform:
    """
    质心初始化 + 多分辨率刚性（可选仿射）互信息配准。

    fixed = CT，moving = MR。返回把 MR 映射到 CT 空间的变换。
    """
    return _run_global(fixed, moving, with_affine)[0]


def _run_reverse(fixed: sitk.Image, moving: sitk.Image, seed: int = 42):
    """
    反向刚体：交换 fixed/moving 角色后再取逆。

    为什么有效（2026-10-18 实测）：CT 与 MR 的层厚差很大（CT z 间距 3–5 mm，
    MR ≈2.96 mm），互信息地形与「谁被重采样」有关。把 CT 当 moving、MR 当 fixed
    并使用更粗的金字塔 [8,4,2,1]/[4,2,1,0]，会落到一个明显更好的盆地：
    017–024 八例中 7 例优于现行（018 全局 DSC 0.321→0.600，全体均值 +0.066）。
    """
    tx0 = sitk.CenteredTransformInitializer(
        fixed, moving, sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.GEOMETRY)
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    R.SetMetricSamplingStrategy(R.RANDOM)
    R.SetMetricSamplingPercentage(0.10, seed=seed)
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsRegularStepGradientDescent(
        learningRate=2.0, minStep=1e-4, numberOfIterations=500)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel([8, 4, 2, 1])
    R.SetSmoothingSigmasPerLevel([4, 2, 1, 0])
    R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    R.SetInitialTransform(tx0, inPlace=False)
    # fixed=MR, moving=CT ⇒ 得到 CT→MR 的变换，取逆得 MR→CT
    return R.Execute(fixed, moving).GetInverse()


def _common_mi(fixed: sitk.Image, moving: sitk.Image, tx, bins: int = 64,
               body: np.ndarray | None = None) -> float:
    """
    统一口径的图像相似度：把 moving(MR) 按 tx 重采样到 fixed(CT) 网格，
    在 CT 身体掩膜内计算直方图互信息（越大越好）。

    为什么要统一口径：刚体/仿射/反向三个候选的 Mattes metric 不能直接比较
    （采样与角色不同），必须在同一个 CT 网格、同一个掩膜上重算。
    2026-10-18 实测：该指标在 8 例上与「DSC 最优候选」一致 7/8，
    唯一不一致是 MI 打平且 DSC 仅差 0.007。
    """
    from data.bodyloc import body_mask_ct          # 局部导入，避免循环依赖
    rf = sitk.ResampleImageFilter()
    rf.SetReferenceImage(fixed)
    rf.SetTransform(tx)
    rf.SetInterpolator(sitk.sitkLinear)
    rf.SetDefaultPixelValue(0)
    rf.SetOutputPixelType(sitk.sitkFloat32)
    warped = sitk.GetArrayFromImage(rf.Execute(moving))
    if body is None:
        body = np.asarray(body_mask_ct(fixed)) > 0
    x = sitk.GetArrayFromImage(fixed)[body].astype(np.float64)
    y = warped[body].astype(np.float64)
    h, _, _ = np.histogram2d(x, y, bins=bins)
    p = h / max(h.sum(), 1)
    px = p.sum(1, keepdims=True)
    py = p.sum(0, keepdims=True)
    nz = p > 0
    return float((p[nz] * np.log(p[nz] / (px @ py)[nz])).sum())


def register_global(fixed: sitk.Image, moving: sitk.Image, seed: int = 42,
                    with_reverse: bool = True):
    """
    🔑 阶段 1 自动择优（2026-10-09 新增，2026-10-18 加入反向候选）

    候选池：
      A. **刚体优先；仅当刚体未收敛时才启用仿射**（原逻辑）
      B. **反向刚体**（fixed/moving 互换 + 粗金字塔，再取逆）

    择优依据：两者都换算到 CT 网格后，在 CT 身体掩膜内重算**统一口径的
    直方图互信息**，取更高者。全程只用图像，不用标签，不含任何病例专用偏移。

    历史依据：
      - 只用刚体：018 撞满迭代上限仍不收敛（DSC 0.178），需仿射才有 0.321。
      - 只用仿射：024 的仿射解会被缩放/剪切畸变砸到 0.12（刚体 0.470）。
      - 旧版「刚体是否收敛」作闸门能保住 024，但对 018 无解。
      - 2026-10-18：反向刚体对 018 给出**物理合理**的解（DSC 0.600），
        且 8 例中 7 例优于现行；统一 MI 择优与 DSC 最优一致 7/8（022 为平局）。

    返回 (变换, 模式字符串)，模式为 'rigid' / 'affine' / 'reverse'。
    """
    tx_r, mi_r, stop_r = _run_global(fixed, moving, False, seed)
    if "Maximum number of iterations" not in stop_r:
        tx_a, mode_a = tx_r, "rigid"
    else:
        tx_a, mi_a, _ = _run_global(fixed, moving, True, seed)
        tx_a, mode_a = (tx_a, "affine") if mi_a < mi_r else (tx_r, "rigid")
        # 注：Mattes MI 取负 ⇒ metric 越小越好；这里沿用旧逻辑

    if not with_reverse:
        return tx_a, mode_a

    from data.bodyloc import body_mask_ct
    body = np.asarray(body_mask_ct(fixed)) > 0
    mi_a_common = _common_mi(fixed, moving, tx_a, body=body)
    try:
        tx_rev = _run_reverse(moving, fixed, seed)
        mi_rev = _common_mi(fixed, moving, tx_rev, body=body)
    except Exception:
        return tx_a, mode_a
    if mi_rev > mi_a_common:
        return tx_rev, "reverse"
    return tx_a, mode_a


def transform_to_field(tx: sitk.Transform, ref: sitk.Image) -> sitk.Image:
    """
    把任意变换离散成 CT 网格上的形变场（3 分量，**物理 mm** 单位）。

    约定：field(p) = MR 中对应位置 - p，即 warped(p) = MR(p + field(p))。
    与 code/README.md 第 4 节一致。

    ⚠️ 2026-10-09 修正：单位是**物理 mm**，不是体素。dsc_eval 用的
    DisplacementFieldTransform 按物理空间解释位移，故此处**不要**除以 spacing。
    见 report/03_运行日志.md R-002。

    实现：用 ITK 原生 `sitk.TransformToDisplacementField` 一次性完成。
    （原先为逐体素 Python 循环，512×512×82 需数分钟；换成 filter 后 <1 秒。）
    注意该接口第 3 个参数是 **size 向量**，不是参考图像。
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
def run_case(case: str, root: Path, save_dir: Path | None,
             with_affine: bool) -> dict:
    fs = locate(root / case)
    ct = sitk.ReadImage(str(fs["ct"]), sitk.sitkFloat32)
    mr = sitk.ReadImage(str(fs["mr"]), sitk.sitkFloat32)

    ct_lab = load_label_canonical(fs["ct_label"], case)
    mr_lab = load_label_canonical(fs["mr_label"], case)

    t0 = time.time()
    tx = register_rigid(ct, mr, with_affine=with_affine)
    dt = time.time() - t0

    # MR 标签按变换重采样到 CT 网格
    res = sitk.ResampleImageFilter()
    res.SetReferenceImage(ct)
    res.SetTransform(tx)
    res.SetInterpolator(sitk.sitkNearestNeighbor)
    res.SetDefaultPixelValue(0)
    mr_lab_img = sitk.GetImageFromArray(mr_lab.astype(np.float32))
    mr_lab_img.CopyInformation(sitk.ReadImage(str(fs["mr"])))
    warped = np.rint(sitk.GetArrayFromImage(res.Execute(mr_lab_img))).astype(np.int32)

    row = {"case": case, "sec": round(dt, 1)}
    per = {}
    for v in ORGANS:
        d = dice(ct_lab == v, warped == v)
        per[CANONICAL[v]] = d
        row[f"dsc_{CANONICAL[v]}"] = None if d is None else round(d, 4)
    defined = [d for d in per.values() if d is not None]
    row["dsc"] = round(float(np.mean(defined)), 4) if defined else None

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        fld = transform_to_field(tx, ct)
        # 统一命名 pair_{case}，与 processed 数据、dsc_eval CLI 保持一致
        name = case if case.startswith("pair_") else f"pair_{case}"
        sitk.WriteImage(fld, str(save_dir / f"{name}.nii.gz"))

    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--save-fields", default=None,
                    help="把刚性形变场存成 NIfTI 的目录（可选）")
    ap.add_argument("--cases", default=None, help="逗号分隔，默认全部")
    ap.add_argument("--affine", action="store_true",
                    help="用仿射而非刚体（更灵活，但更易过拟合）")
    args = ap.parse_args()

    root = Path(args.root)
    cases = (sorted(c.strip().zfill(3) for c in args.cases.split(","))
             if args.cases else sorted(p.name for p in root.iterdir() if p.is_dir()))
    save_dir = Path(args.save_fields) if args.save_fields else None

    print(f"刚性基线 | {len(cases)} 例 | {'仿射' if args.affine else '刚体'} | 固定=CT 浮动=MR")
    print("-" * 76)
    print(f"{'病例':<7}{'dsc':>8}{'肝':>9}{'脾':>9}{'肾':>9}{'耗时s':>8}")

    rows = []
    for case in cases:
        try:
            r = run_case(case, root, save_dir, args.affine)
            rows.append(r)
            def f(k):                                                       # noqa: E306
                return "  --  " if r.get(k) is None else f"{r[k]:.4f}"
            print(f"{case:<7}{f('dsc'):>8}"
                  f"{f('dsc_liver'):>9}{f('dsc_spleen'):>9}{f('dsc_kidney'):>9}"
                  f"{r['sec']:>8}")
        except Exception as exc:                                        # noqa: BLE001
            print(f"{case:<7}  失败: {type(exc).__name__}: {str(exc)[:70]}")

    ok = [r["dsc"] for r in rows if r.get("dsc") is not None]
    if ok:
        import math
        s = sorted(ok)
        k = max(1, math.ceil(0.3 * len(s)))
        print("-" * 76)
        print(f"完成 {len(ok)}/{len(cases)} 例")
        print(f"平均 DSC    : {np.mean(ok):.4f}")
        print(f"DSC30(最差{k}例): {np.mean(s[:k]):.4f}")

    if args.out:
        out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
        cols = ["case", "dsc", "dsc_liver", "dsc_spleen", "dsc_kidney", "sec"]
        with out.open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader(); w.writerows(rows)
        print(f"报告: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
