# -*- coding: utf-8 -*-
"""
把「已全局对齐」的数据重采样到统一的**分析网格**，供形变网络训练/推理使用。

分析网格
--------
    间距 4.0 mm 各向同性，体积 96×96×96（覆盖 384 mm 立方体）
    方向与 CT 一致；中心由**图像**（身体最宽层段质心）决定，**不使用任何标签**

为什么是 96³@4mm（而不是 128³@3mm）
-----------------------------------
原数据网格差异极大（A 组 192×160×192@2mm；C 组 512×512×82@(0.98,0.98,5)），
网络必须吃固定尺寸 tensor。96³@4mm 覆盖 384 mm，足以容下全部腹部器官
（24/24 例实测器官全部落入，最小边距 25mm），且在 RTX 4060 8GB 上训练无压力。
⚠️ 旧版文档头曾误写「128³@3mm」，与实际常量不符，已更正。

标签的职责（交接文档 5.1）
--------------------------
    图像预处理**只依赖 CT / MR 与元信息**；标签是**可选附属输入**。
    标签可以用于训练/评分，**不得用于输入定位、候选选择或裁剪区域**。
    因此本脚本在缺标签时照常产出图像与几何；标签产物缺则跳过。

产出（默认 `01_data/analysis_imageonly_v1/`）
--------------------------------------------
    {case}_ct.npy      float16  归一化到 [0,1] 的 CT
    {case}_mr.npy      float16  归一化到 [0,1] 的 MR（对齐后）
    {case}_ctlab.npy   uint8    统一编码标签（存在才产出）
    {case}_mrlab.npy   uint8
    _geom.json                 每例几何（origin/spacing/direction/size）
    _meta.json                 预处理版本与全部配置摘要（可追溯）

用法
----
    python 02_code/models/vm_prep.py --aligned 01_data/aligned \
        --out 01_data/analysis_imageonly_v1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.bodyloc import anchor_physical_point  # noqa: E402
from common.preproc_id import algo_fingerprint  # noqa: E402

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

SPACING = 4.0
SIZE = 96
PREPROC_VERSION = "imageonly_v1"

# CT 窗宽窗位（腹部）：-250 ~ 250 HU
CT_LO, CT_HI = -250.0, 250.0


def analysis_origin_image(ct: sitk.Image, mr: sitk.Image) -> tuple:
    """图像驱动的分析网格原点（立方体中心 = 身体最宽层段质心）。"""
    phys = np.array(anchor_physical_point(ct, mr, mode="image"))
    d = np.array(ct.GetDirection()).reshape(3, 3)
    origin = phys - d @ (np.array([SPACING] * 3) * (SIZE - 1) / 2.0)
    return tuple(float(v) for v in origin)


def analysis_origin_label(ct: sitk.Image, ct_lab: np.ndarray) -> tuple:
    """旧行为（仅诊断/对照用）：中心 = CT 器官质心。**正式流程不要用**。"""
    m = ct_lab > 0
    if m.sum() < 100:
        raise ValueError("标签为空，label 模式不可用")
    idx = np.array(np.nonzero(m), dtype=np.float64).mean(axis=1)
    phys = np.array(ct.TransformContinuousIndexToPhysicalPoint(
        tuple(float(v) for v in idx[::-1])))
    d = np.array(ct.GetDirection()).reshape(3, 3)
    return tuple(float(v) for v in phys - d @ (np.array([SPACING] * 3) * (SIZE - 1) / 2.0))


def resample(img: sitk.Image, origin, direction, interp, out_f32=True) -> sitk.Image:
    rf = sitk.ResampleImageFilter()
    rf.SetSize([SIZE] * 3)
    rf.SetOutputSpacing([SPACING] * 3)
    rf.SetOutputOrigin(origin)
    rf.SetOutputDirection(direction)
    rf.SetInterpolator(interp)
    rf.SetDefaultPixelValue(0.0)
    rf.SetOutputPixelType(sitk.sitkFloat32 if out_f32 else sitk.sitkUInt8)
    return rf.Execute(img)


def norm_ct(arr: np.ndarray) -> np.ndarray:
    return np.clip((arr - CT_LO) / (CT_HI - CT_LO), 0.0, 1.0).astype(np.float16)


def norm_mr(arr: np.ndarray) -> np.ndarray:
    body = arr[arr > 0]
    if body.size < 100:
        body = arr.ravel()
    lo, hi = np.percentile(body, [1.0, 99.0])
    if hi <= lo:
        hi = lo + 1.0
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float16)


def main() -> int:
    # 2026-10-19：分辨率参数化。resample()/analysis_origin_image() 在运行时读全局，
    # 因此这里改全局即可，不改变默认行为（默认仍是 96³@4mm）。
    global SPACING, SIZE, PREPROC_VERSION

    ap = argparse.ArgumentParser()
    ap.add_argument("--aligned", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default=None)
    ap.add_argument("--center-mode", default="image", choices=["image", "label"],
                    help="分析网格中心：image=身体区域(默认，合规)；label=CT器官质心(仅对照)")
    ap.add_argument("--spacing", type=float, default=SPACING,
                    help="分析网格各向同性间距 mm（默认 4.0）")
    ap.add_argument("--size", type=int, default=SIZE,
                    help="分析网格边长（默认 96）")
    ap.add_argument("--preproc-version", default=PREPROC_VERSION,
                    help="写入 _meta 的预处理版本串（换网格时应改，便于追溯）")
    args = ap.parse_args()

    SPACING, SIZE, PREPROC_VERSION = args.spacing, args.size, args.preproc_version

    al, out = Path(args.aligned), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cases = ([c.strip() if c.strip().startswith("pair_") else f"pair_{c.strip()}"
              for c in args.cases.split(",")] if args.cases
             else sorted(p.name[:-len(".nii.gz")] for p in (al / "ct").glob("*.nii.gz")))

    t0 = time.time()
    geoms, summary = {}, []
    for case in cases:
        ct = sitk.ReadImage(str(al / "ct" / f"{case}.nii.gz"), sitk.sitkFloat32)
        mr = sitk.ReadImage(str(al / "mr" / f"{case}.nii.gz"), sitk.sitkFloat32)

        ctl_path = al / "ct_label" / f"{case}.nii.gz"
        mrl_path = al / "mr_label" / f"{case}.nii.gz"
        has_lab = ctl_path.exists() and mrl_path.exists()
        ctl = sitk.ReadImage(str(ctl_path)) if ctl_path.exists() else None
        mrl = sitk.ReadImage(str(mrl_path)) if mrl_path.exists() else None

        if args.center_mode == "label":
            origin = analysis_origin_label(ct, sitk.GetArrayFromImage(ctl))
        else:
            origin = analysis_origin_image(ct, mr)
        direction = ct.GetDirection()

        ct_a = resample(ct, origin, direction, sitk.sitkLinear)
        mr_a = resample(mr, origin, direction, sitk.sitkLinear)
        np.save(out / f"{case}_ct.npy", norm_ct(sitk.GetArrayFromImage(ct_a)))
        np.save(out / f"{case}_mr.npy", norm_mr(sitk.GetArrayFromImage(mr_a)))

        warn = ""
        if has_lab:
            ctl_a = resample(sitk.Cast(ctl, sitk.sitkFloat32), origin, direction,
                             sitk.sitkNearestNeighbor, out_f32=False)
            mrl_a = resample(sitk.Cast(mrl, sitk.sitkFloat32), origin, direction,
                             sitk.sitkNearestNeighbor, out_f32=False)
            np.save(out / f"{case}_ctlab.npy", sitk.GetArrayFromImage(ctl_a).astype(np.uint8))
            np.save(out / f"{case}_mrlab.npy", sitk.GetArrayFromImage(mrl_a).astype(np.uint8))
            # 器官是否落在网格内（越界会静默丢失）——只报体素占比，超阈值才警告
            o = sitk.GetArrayFromImage(ctl_a).astype(np.uint8)
            m = sitk.GetArrayFromImage(mrl_a).astype(np.uint8)
            ct_lab_raw = sitk.GetArrayFromImage(ctl)
            ratio = (ct.GetSpacing()[0] * ct.GetSpacing()[1] * ct.GetSpacing()[2]
                     / SPACING ** 3)
            for v, name in ((1, "肝"), (2, "脾"), (3, "肾")):
                orig = int((ct_lab_raw == v).sum()) * ratio
                if orig > 50 and (o == v).sum() < 0.5 * orig:
                    warn += f" ⚠️CT{name}越界"
            print(f"  {case} CT 肝={(o == 1).sum()} 脾={(o == 2).sum()} 肾={(o == 3).sum()} | "
                  f"MR 肝={(m == 1).sum()} 脾={(m == 2).sum()} 肾={(m == 3).sum()}{warn}",
                  flush=True)
        else:
            print(f"  {case} （无标签，仅产出图像）{warn}", flush=True)

        geoms[case] = {"origin": list(origin), "spacing": [SPACING] * 3,
                       "direction": list(direction), "size": [SIZE] * 3}
        summary.append({"case": case, "has_label": has_lab})

    with open(out / "_geom.json", "w", encoding="utf-8") as f:
        json.dump(geoms, f, indent=1)

    meta = {
        "preproc_version": PREPROC_VERSION,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "center_mode": args.center_mode,
        "spacing_mm": SPACING,
        "size": SIZE,
        "norm": {"ct": f"clip((HU-{CT_LO})/({CT_HI}-{CT_LO}),0,1)",
                 "mr": "p1-p99 of body (>0) -> [0,1]"},
        "source_aligned": str(al).replace("\\", "/"),
        "anatomical_direction": "同 CT（未重定向）",
        "cases": summary,
        "n_cases": len(cases),
        "n_with_label": int(sum(s["has_label"] for s in summary)),
    }
    # 🔴 2026-10-17 P0-1：额外记录**算法指纹**（只含算法字段，与病例集合无关）。
    #    旧字段的整表哈希把 cases/n_cases 也算了进去，测试集一进来必然失配。
    meta["algo_sha256"] = algo_fingerprint(meta)
    with open(out / "_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)

    print(f"\n完成 {len(cases)} 例（含标签 {meta['n_with_label']}）→ {out}"
          f"  [{time.time()-t0:.1f}s]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
