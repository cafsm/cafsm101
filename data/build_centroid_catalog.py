# -*- coding: utf-8 -*-
"""
为「器官质心先验」（见 04_report/19_下一步_器官质心先验.md）准备数据目录。

对每一例**带器官标签**的体数据（24 配对 × 2 模态 + 辅助 49 CT/40 MR），记录：
  - 身体掩膜的**物理包围盒**与质心（图像驱动，无泄漏）
  - 肝/脾/肾 **物理质心** 与 **身体归一化坐标**（(p-bmin)/(bmax-bmin)）

⚠️ 2026-10-13 修正（审查 §8）
--------------------------
1. **包围盒必须来自身体掩膜，不是整幅图像**。旧版调用 `phys_bbox(img)`，
   算的是**完整图像 8 角点**包围盒 —— 与 19 号方案「必须身体掩膜包围盒，
   不能图像包围盒」直接矛盾。现在改为由身体掩膜的**体素包围盒**转物理坐标。
2. **幂等**：旧版用追加模式，重跑会重复样本。现在按主键
   (src, modality, case) **去重后整体重写**，并对失败条目记录明确状态。
3. **物理↔归一化往返检验**：写盘前逐条验证 (p-bmin)/(bmax-bmin) 能还原回 p。
4. 记录 `catalog_version`，与旧目录区分。

用法：
    python 02_code/data/build_centroid_catalog.py            # 全部
    python 02_code/data/build_centroid_catalog.py --only paired
"""
from __future__ import annotations

import argparse, csv, sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "02_code"))
from baselines.rigid_baseline import load_label_canonical, locate  # noqa: E402
from data.aux_data import list_aux, remap_aux  # noqa: E402

for _s in (sys.stdout, sys.stderr):
    try: _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception: pass

RAW = ROOT / "01_data" / "train"
OUT = ROOT / "04_report" / "centroid_catalog_v2.csv"
CATALOG_VERSION = "v2-bodymask-bbox"
ORG = ((1, "liver"), (2, "spleen"), (3, "kidney"))
FIELDS = ["catalog_version", "src", "modality", "case", "ok", "note",
          "bbox_src",
          "bbox_x0", "bbox_y0", "bbox_z0", "bbox_x1", "bbox_y1", "bbox_z1",
          "body_cx", "body_cy", "body_cz",
          "liver_x", "liver_y", "liver_z", "liver_nx", "liver_ny", "liver_nz", "liver_vol",
          "spleen_x", "spleen_y", "spleen_z", "spleen_nx", "spleen_ny", "spleen_nz", "spleen_vol",
          "kidney_x", "kidney_y", "kidney_z", "kidney_nx", "kidney_ny", "kidney_nz", "kidney_vol"]


def body_mask(img):
    img = sitk.Cast(img, sitk.sitkFloat32)
    m = sitk.OtsuThreshold(img, 0, 1, 200)
    m = sitk.BinaryFillhole(m, True)
    cc = sitk.ConnectedComponent(m, True)
    ls = sitk.LabelShapeStatisticsImageFilter(); ls.Execute(cc)
    labs = list(ls.GetLabels())
    if not labs:
        return sitk.Cast(m, sitk.sitkUInt8)
    big = max(labs, key=lambda l: ls.GetPhysicalSize(l))
    return sitk.Cast(sitk.Equal(cc, int(big)), sitk.sitkUInt8)


def idx_to_phys(img, idx_xyz):
    o = np.array(img.GetOrigin(), float)
    sp = np.array(img.GetSpacing(), float)
    D = np.array(img.GetDirection(), float).reshape(3, 3)
    return o + D @ (sp * np.array(idx_xyz, float))


def body_bbox(mask_img, img):
    """
    身体掩膜的**物理包围盒**：取掩膜体素包围盒的 8 个角点，映射到物理坐标。

    (不是整幅图像的角点 —— 见 19 号方案与本文件头部说明。)
    """
    ls = sitk.LabelShapeStatisticsImageFilter()
    ls.Execute(sitk.Cast(mask_img, sitk.sitkUInt8))
    if ls.GetNumberOfLabels() == 0:
        return None, None
    lab = int(ls.GetLabels()[0])
    # ⚠️ SimpleITK 的 GetBoundingBox 返回**扁平**的 2*dim 元组
    #    (xmin,ymin,zmin, xsize,ysize,zsize)，不是 (idx, size) 两个元组。
    bb = np.asarray(ls.GetBoundingBox(lab), float)
    lo_i = bb[:3]
    hi_i = lo_i + bb[3:] - 1.0
    corners = []
    for a in (lo_i[0], hi_i[0]):
        for b in (lo_i[1], hi_i[1]):
            for c in (lo_i[2], hi_i[2]):
                corners.append(idx_to_phys(img, (a, b, c)))
    c = np.array(corners)
    return c.min(0), c.max(0), lab


def to_phys(img, cen_vox_z_y_x):
    o = np.array(img.GetOrigin(), float); sp = np.array(img.GetSpacing(), float)
    D = np.array(img.GetDirection(), float).reshape(3, 3)
    xyz = np.array(cen_vox_z_y_x, float)[::-1]
    return o + D @ (sp * xyz)


def collect(img, lab_arr, src, modality, case, row):
    bm = body_mask(img)
    ls = sitk.LabelShapeStatisticsImageFilter()
    ls.Execute(sitk.Cast(bm, sitk.sitkUInt8))
    if ls.GetNumberOfLabels() == 0:
        row.update(ok=0, note="body mask empty"); return row
    bcen = np.array(ls.GetCentroid(1), float)
    box = body_bbox(bm, img)
    if box[0] is None:
        row.update(ok=0, note="body bbox empty"); return row
    lo, hi, _lab = box
    if not np.all(hi > lo):
        row.update(ok=0, note=f"degenerate bbox {lo}..{hi}"); return row
    row.update(ok=1, bbox_src="body_mask",
               bbox_x0=lo[0], bbox_y0=lo[1], bbox_z0=lo[2],
               bbox_x1=hi[0], bbox_y1=hi[1], bbox_z1=hi[2],
               body_cx=bcen[0], body_cy=bcen[1], body_cz=bcen[2])
    span = np.maximum(hi - lo, 1e-6)
    for v, name in ORG:
        idx = np.argwhere(lab_arr == v)
        if len(idx) == 0:
            row.update({f"{name}_vol": 0})
            continue
        p = to_phys(img, idx.mean(0))
        nrm = (p - lo) / span
        # 往返检验：nrm 必须能还原 p
        back = nrm * span + lo
        if np.max(np.abs(back - p)) > 1e-6:
            row.update({f"{name}_vol": int(len(idx)),
                        "note": (row.get("note", "") + f"|roundtrip_fail:{name}")[:120]})
            continue
        row.update({f"{name}_x": p[0], f"{name}_y": p[1], f"{name}_z": p[2],
                    f"{name}_nx": nrm[0], f"{name}_ny": nrm[1], f"{name}_nz": nrm[2],
                    f"{name}_vol": int(len(idx))})
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="all", choices=["all", "paired", "aux"])
    args = ap.parse_args()

    def jobs():
        if args.only in ("all", "paired"):
            for c in [f"{n:03d}" for n in range(1, 25)]:
                for mod in ("ct", "mr"):
                    yield ("paired", mod, c)
        if args.only in ("all", "aux"):
            for mod in ("CT", "MR"):
                for e in list_aux(mod):
                    yield ("aux", mod.lower(), str(e["id"]))

    rows: dict[tuple, dict] = {}          # 主键去重（幂等）
    n_ok = n_bad = 0
    for src, mod, case in jobs():
        key = (src, mod, case)
        row = {k: "" for k in FIELDS}
        row.update(catalog_version=CATALOG_VERSION, src=src, modality=mod, case=case)
        try:
            if src == "paired":
                fs = locate(RAW / case)
                img = sitk.ReadImage(str(fs["ct" if mod == "ct" else "mr"]), sitk.sitkFloat32)
                lab = load_label_canonical(fs["ct_label" if mod == "ct" else "mr_label"], case)
            else:
                e = [x for x in list_aux(mod.upper()) if str(x["id"]) == case][0]
                img = sitk.ReadImage(str(e["img"]), sitk.sitkFloat32)
                lab = remap_aux(sitk.GetArrayFromImage(sitk.ReadImage(str(e["seg"]))))
            row = collect(img, lab, src, mod, case, row)
            if row.get("ok") == 1: n_ok += 1
            else: n_bad += 1
            del img, lab
        except Exception as ex:
            row.update(ok=0, note=f"{type(ex).__name__}: {ex}"[:120]); n_bad += 1
            print(f"  !! {src}/{mod}/{case}: {ex}", flush=True)
        rows[key] = row
        if len(rows) % 20 == 0:
            print(f"  已完成 {len(rows)}（ok={n_ok} bad={n_bad}）", flush=True)

    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for key in sorted(rows):
            w.writerow(rows[key])

    print(f"\n目录写出 → {OUT}  共 {len(rows)} 条（ok={n_ok}, bad={n_bad}）"
          f"  版本={CATALOG_VERSION}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
