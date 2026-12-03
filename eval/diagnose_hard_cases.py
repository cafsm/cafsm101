# -*- coding: utf-8 -*-
"""
困难病例诊断（交接文档第 7 节）：几何 → 覆盖 → 裁剪 → 全局优化 → 残差形变。

对指定病例输出：
    - 数值诊断 CSV：原始几何、全局配准模式/耗时、分析立方体对器官的覆盖率、
      位移分位数、异常位移比例、折叠（负 Jacobian）比例、逐器官 DSC
    - 图像对照 PNG：轴/冠/矢三面，CT 与 warp 后 MR 叠加，含标签轮廓
      （**标签只用于离线分析，不参与任何推理**）

用法
----
    python 02_code/eval/diagnose_hard_cases.py --cases 018,024 \
        --aligned 01_data/aligned_v1 --analysis 01_data/analysis_imageonly_v1 \
        --pred 06_tmp/experiments/B0_global/fields --out 04_report/figs/hardcase
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.dsc_eval import ORGAN_NAMES, dice  # noqa: E402

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def jacobian_folding(field: sitk.Image, thresh: float = 0.0):
    """
    折叠比例：**ITK 原生** `DisplacementFieldJacobianDeterminant` 计算
    Jacobian 行列式，统计 det <= thresh 的比例。

    ⚠️ 不要自己按「索引空间差分」手算：在**非各向同性 spacing** 下会算错
    （实测 018 手算得 -0.58/全负，ITK 原生为 +0.50~+0.74，全正 —— 手算错）。
    """
    jd = sitk.DisplacementFieldJacobianDeterminant(
        sitk.Cast(field, sitk.sitkVectorFloat64))
    det = sitk.GetArrayFromImage(jd)
    return float((det <= thresh).mean()), float(np.percentile(det, 1))


def cube_coverage(aligned: Path, analysis: Path, case: str, geom: dict,
                  label: str) -> float:
    """器官落在分析立方体内的比例（离线诊断用；标签不参与推理）。"""
    lab = sitk.ReadImage(str(aligned / "ct_label" / f"{case}.nii.gz"))
    arr = sitk.GetArrayFromImage(lab)
    idx = np.array(np.nonzero(arr > 0), dtype=np.float64)
    if idx.shape[1] == 0:
        return float("nan")
    D = np.array(lab.GetDirection()).reshape(3, 3)
    sp = np.array(lab.GetSpacing())
    phys = np.array(lab.GetOrigin())[:, None] + D @ (sp[:, None] * idx[::-1])
    gc = np.array(geom["direction"]).reshape(3, 3)
    o = np.array(geom["origin"]) + gc @ (np.array(geom["spacing"]) * (95) / 2.0)
    loc = (gc.T @ (phys - o[:, None])) / float(geom["spacing"][0]) + 47.5
    inside = np.all((loc >= 0) & (loc < 96), axis=0)
    return float(inside.mean())


def make_figure(aligned: Path, case: str, out: Path) -> None:
    ct = sitk.GetArrayFromImage(sitk.ReadImage(str(aligned / "ct" / f"{case}.nii.gz")))
    mr = sitk.GetArrayFromImage(sitk.ReadImage(str(aligned / "mr" / f"{case}.nii.gz")))
    mrl = sitk.GetArrayFromImage(sitk.ReadImage(str(aligned / "mr_label" / f"{case}.nii.gz")))
    ctl = sitk.GetArrayFromImage(sitk.ReadImage(str(aligned / "ct_label" / f"{case}.nii.gz")))

    # 过器官质心的三面
    idx = np.array(np.nonzero(ctl > 0), dtype=np.float64)
    if idx.shape[1] == 0:
        return
    cz, cy, cx = (int(v) for v in idx.mean(axis=1))
    planes = [("轴状 axial", ct[cz], mr[cz], ctl[cz], mrl[cz]),
              ("冠状 coronal", ct[:, cy], mr[:, cy], ctl[:, cy], mrl[:, cy]),
              ("矢状 sagittal", ct[:, :, cx], mr[:, :, cx], ctl[:, :, cx], mrl[:, :, cx])]
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for j, (name, c, v, cl, vl) in enumerate(planes):
        axes[0, j].imshow(np.rot90(c), cmap="gray", vmin=-200, vmax=300)
        axes[0, j].contour(np.rot90(cl), levels=[0.5, 1.5, 2.5], colors=["r", "g", "b"])
        axes[0, j].set_title(f"{case} {name}  CT + CT标签轮廓")
        axes[1, j].imshow(np.rot90(v), cmap="gray")
        axes[1, j].contour(np.rot90(vl), levels=[0.5, 1.5, 2.5], colors=["r", "g", "b"])
        axes[1, j].set_title(f"{case} {name}  warp后MR + MR标签轮廓")
        for ax in (axes[0, j], axes[1, j]):
            ax.axis("off")
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{case}_planes.png", dpi=110)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="018,024")
    ap.add_argument("--aligned", required=True)
    ap.add_argument("--analysis", required=True)
    ap.add_argument("--pred", required=True, help="形变场目录（CT 网格）")
    ap.add_argument("--ct-label", default=None, help="默认取 aligned/ct_label")
    ap.add_argument("--mr-label", default=None, help="默认取 processed/mr_label")
    ap.add_argument("--out", default="04_report/figs/hardcase")
    args = ap.parse_args()

    aligned, analysis = Path(args.aligned), Path(args.analysis)
    pred = Path(args.pred)
    out = Path(args.out)
    geom = json.load(open(analysis / "_geom.json", encoding="utf-8"))
    meta = {}
    mp = aligned / "_meta.csv"
    if mp.exists():
        for r in csv.DictReader(mp.open(encoding="utf-8")):
            meta[r["case"]] = r
    ct_lab_dir = Path(args.ct_label) if args.ct_label else aligned / "ct_label"
    mr_lab_dir = Path(args.mr_label) if args.mr_label else Path("01_data/processed/mr_label")

    rows = []
    for c in [x.strip() for x in args.cases.split(",")]:
        case = c if c.startswith("pair_") else f"pair_{c.zfill(3)}"
        ct = sitk.ReadImage(str(aligned / "ct" / f"{case}.nii.gz"))
        field = sitk.ReadImage(str(pred / f"{case}.nii.gz"))
        u = sitk.GetArrayFromImage(field).astype(np.float64)
        mag = np.linalg.norm(u, axis=-1)
        fold_frac, det_p1 = jacobian_folding(field)

        # 逐器官 DSC（离线，仅诊断）
        r = sitk.ResampleImageFilter()
        r.SetReferenceImage(ct)
        r.SetTransform(sitk.DisplacementFieldTransform(sitk.Cast(field, sitk.sitkVectorFloat64)))
        r.SetInterpolator(sitk.sitkNearestNeighbor)
        r.SetDefaultPixelValue(0)
        w = np.rint(sitk.GetArrayFromImage(r.Execute(
            sitk.Cast(sitk.ReadImage(str(mr_lab_dir / f"{case}.nii.gz")), sitk.sitkFloat32)))).astype(np.int32)
        ca = sitk.GetArrayFromImage(sitk.ReadImage(str(ct_lab_dir / f"{case}.nii.gz")))
        per = {ORGAN_NAMES[v]: dice(ca == v, w == v) for v in ORGAN_NAMES}
        vals = [v for v in per.values() if v is not None]
        dsc = float(np.mean(vals)) if vals else float("nan")

        rows.append({
            "case": case,
            "rawCT": meta.get(case, {}).get("size", ""),
            "global_mode": meta.get(case, {}).get("mode", ""),
            "global_sec": meta.get(case, {}).get("sec", ""),
            "cube覆盖_CT器官": round(cube_coverage(aligned, analysis, case, geom[case], "ct"), 4),
            "位移中位mm": round(float(np.median(mag)), 1),
            "位移标准差mm": round(float(mag.std()), 1),
            "位移p99mm": round(float(np.percentile(mag, 99)), 1),
            "折叠比例": round(fold_frac, 5),
            "detJ_p1": round(det_p1, 3),
            "DSC": round(dsc, 4),
            **{f"DSC_{k}": ("" if v is None else round(v, 4)) for k, v in per.items()},
        })
        make_figure(aligned, case, out)
        print(f"  {case}: DSC={dsc:.4f} 折叠={fold_frac:.5f} "
              f"位移中位={np.median(mag):.1f}mm 标准差={mag.std():.1f}mm")

    out.mkdir(parents=True, exist_ok=True)
    with (out / "hardcase_diagnosis.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wtr.writeheader()
        wtr.writerows(rows)
    print(f"→ {out / 'hardcase_diagnosis.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
