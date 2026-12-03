# -*- coding: utf-8 -*-
"""
把**辅助未配对数据**（BCV CT / CHAOS MR）重采样到与主分析网格一致的口径，
供器官质心回归器扩充训练集。

要点
----
- 辅助数据**单模态、无配对** ⇒ 直接以**该图像自身**的身体掩膜锚点定网格中心
  （`bodyloc.anchor_physical_point(img, None)`；与主机 `vm_prep.py` 的 CT 锚点规则一致）。
- 标签编码：BCV 与 CHAOS 在本批次均为 1=肝 2=脾 3=右肾 4=左肾
  ⇒ 统一映射 `1→1, 2→2, 3→3, 4→3`（左右肾合并，与主机一致）。
- 必须遵守 `01_data/extra/EXCLUDE.txt`（如 CT/0036 数据截断）。

产出（默认 `01_data/aux_analysis_v1/`）
    auxCT0001_ct.npy / auxCT0001_ctlab.npy
    auxMR0001_mr.npy / auxMR0001_mrlab.npy

用法
----
    python 02_code/data/prep_aux_analysis.py \
        --extra 01_data/extra --out 01_data/aux_analysis_v1
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.bodyloc import anchor_physical_point          # noqa: E402
from models.vm_prep import norm_ct, norm_mr, SPACING, SIZE  # noqa: E402

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

LAB_MAP = {1: 1, 2: 2, 3: 3, 4: 3}          # 肝/脾/肾(+左右合并)


def load_exclude(extra: Path) -> set:
    """读取 EXCLUDE.txt，返回 {'CT/0036', ...} 形式的大写键。"""
    p = extra / "EXCLUDE.txt"
    out = set()
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.split("#")[0].strip()
        if line:
            out.add(line.upper())
    return out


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


def anchor_single(img: sitk.Image) -> tuple:
    phys = np.array(anchor_physical_point(img, None, mode="image"))
    d = np.array(img.GetDirection()).reshape(3, 3)
    return tuple(float(v) for v in phys - d @ (np.array([SPACING] * 3) * (SIZE - 1) / 2.0))


def process_one(img_p: Path, seg_p: Path, prefix: str, out: Path, is_ct: bool) -> dict:
    img = sitk.ReadImage(str(img_p), sitk.sitkFloat32)
    origin = anchor_single(img)
    direction = img.GetDirection()
    img_a = resample(img, origin, direction, sitk.sitkLinear)
    arr = sitk.GetArrayFromImage(img_a)
    np.save(out / f"{prefix}_{'ct' if is_ct else 'mr'}.npy",
            norm_ct(arr) if is_ct else norm_mr(arr))

    n_lab = 0
    if seg_p.exists():
        seg = sitk.Cast(sitk.ReadImage(str(seg_p)), sitk.sitkFloat32)
        seg_a = resample(seg, origin, direction, sitk.sitkNearestNeighbor, out_f32=False)
        lab = sitk.GetArrayFromImage(seg_a).astype(np.uint8)
        remap = np.zeros(5, dtype=np.uint8)
        for k, v in LAB_MAP.items():
            remap[k] = v
        lab = remap[np.clip(lab, 0, 4)]
        np.save(out / f"{prefix}_{'ct' if is_ct else 'mr'}lab.npy", lab)
        n_lab = int((lab > 0).sum())
    return {"prefix": prefix, "label_vox": n_lab}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    extra, out = Path(args.extra), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    excl = load_exclude(extra)
    print(f"排除清单：{sorted(excl)}")

    t0 = time.time()
    n_ok, n_skip = 0, 0
    for is_ct, sub, suf, pfx in ((True, "CT/ct", "bcv_CT", "auxCT"),
                                 (False, "MR/mr", "chaos_MR", "auxMR")):
        d = extra / sub
        for img_p in sorted(d.glob(f"img*_{suf}.nii.gz")):
            num = img_p.name[3:7]
            key = f"{'CT' if is_ct else 'MR'}/{num}"
            if key.upper() in excl:
                print(f"  跳过 {key}（在排除清单）"); n_skip += 1; continue
            seg_p = d / f"seg{num}_{suf}.nii.gz"
            prefix = f"{pfx}{num}"
            try:
                r = process_one(img_p, seg_p, prefix, out, is_ct)
                print(f"  {prefix} 标签体素={r['label_vox']}", flush=True)
                n_ok += 1
            except Exception as e:                       # noqa: BLE001
                print(f"  {prefix} ❌ {type(e).__name__}: {e}", flush=True)
                n_skip += 1
    print(f"\n完成 {n_ok} 例（跳过 {n_skip}）→ {out}  [{time.time()-t0:.1f}s]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
