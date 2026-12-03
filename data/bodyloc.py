# -*- coding: utf-8 -*-
"""
图像驱动的身体/腹部定位（**不使用任何标签**）。

为什么需要
----------
测试集没有标签。旧 `vm_prep.py` 用 **CT 标签质心** 决定分析网格中心，
等于把标签信息带进了「输入构造」——违反交接文档 5.1（标签只能用于监督/评分，
不能用于验证输入定位、候选选择或裁剪区域）。

本模块只依赖 CT / MR 图像与元信息，给出稳定的「腹部锚点」，
供训练 / 验证 / 测试**同一套规则**使用。

锚点规则（最终版）
------------------
1. CT：HU > -300 → 体表掩膜；开运算去毛刺；取**最大连通域**（去掉床板等分离结构）。
2. 逐层统计横截面积 `area[z]`，取 `area >= 0.90 * max(area)` 的层段
   —— 腹部器官所在处正是躯干最宽处（实测：唯一失败的 pair_022 用此规则后
   边距由 -35mm 变为 +56mm；24/24 例器官全部落入 96³@4mm 立方体，最小边距 25mm）。
3. 该层段内身体体素的质心 → 物理坐标。

为什么不用「最高 25% 亮像素质心」（交接文档点名不可假定稳定）：
实测该法在含骨盆/下肢的大视野 CT 上会被拽偏上百毫米，直接把器官切出网格。

离线对照（诊断脚本里才用）：把标签质心当旧锚点比对，正式流程一律传 None。
"""

from __future__ import annotations

import numpy as np
import SimpleITK as sitk

__all__ = [
    "body_mask_ct", "body_mask_mr", "centroid_zyx",
    "widest_slab_centroid", "anchor_physical_point",
]

WIDTH_FRAC = 0.90          # 「躯干最宽层段」阈值
MIN_BODY_VOXELS = 1000


def _largest_cc(mask_img: sitk.Image) -> np.ndarray:
    """返回最大连通域的二值数组（True 为前景），数组序 (z, y, x)。"""
    cc = sitk.ConnectedComponent(sitk.Cast(mask_img, sitk.sitkUInt8))
    rel = sitk.RelabelComponent(cc, sortByObjectSize=True)
    return sitk.GetArrayFromImage(rel) == 1


def body_mask_ct(ct: sitk.Image, hu_lo: float = -300.0,
                 open_radius: int = 2) -> np.ndarray:
    """CT 身体掩膜：非空气 → 开运算 → 最大连通域。数组序 (z, y, x)。"""
    arr = sitk.GetArrayFromImage(ct).astype(np.float32)
    m = sitk.GetImageFromArray((arr > hu_lo).astype(np.uint8))
    m.CopyInformation(ct)
    if open_radius > 0:
        m = sitk.BinaryMorphologicalOpening(m, [open_radius] * 3)
    return _largest_cc(m)


def body_mask_mr(mr: sitk.Image, pct: float = 15.0,
                 open_radius: int = 2) -> np.ndarray:
    """MR 身体掩膜：非零区低分位阈值 → 开运算 → 最大连通域（回退用）。"""
    arr = sitk.GetArrayFromImage(mr).astype(np.float32)
    nz = arr[arr > 0]
    thr = float(np.percentile(nz, pct)) if nz.size > 100 else 0.0
    m = sitk.GetImageFromArray((arr > thr).astype(np.uint8))
    m.CopyInformation(mr)
    if open_radius > 0:
        m = sitk.BinaryMorphologicalOpening(m, [open_radius] * 3)
    return _largest_cc(m)


def centroid_zyx(mask: np.ndarray) -> np.ndarray:
    """质心（数组索引序 z, y, x）。空掩膜报错。"""
    if mask.sum() == 0:
        raise ValueError("掩膜为空，无法定位")
    idx = np.array(np.nonzero(mask), dtype=np.float64)
    return idx.mean(axis=1)


def widest_slab_centroid(mask: np.ndarray, frac: float = WIDTH_FRAC) -> np.ndarray:
    """躯干最宽层段（横截面积 ≥ frac·max）内体素的质心 (z, y, x)。"""
    area = mask.reshape(mask.shape[0], -1).sum(axis=1).astype(np.float64)
    if area.max() <= 0:
        raise ValueError("身体掩膜无前景")
    keep = np.nonzero(area >= frac * area.max())[0]
    lo, hi = int(keep[0]), int(keep[-1])
    sub = np.zeros_like(mask)
    sub[lo:hi + 1] = mask[lo:hi + 1]
    if sub.sum() < MIN_BODY_VOXELS:                 # 层段太薄 → 回退整体质心
        return centroid_zyx(mask)
    return centroid_zyx(sub)


def anchor_physical_point(ct: sitk.Image, mr: sitk.Image | None = None,
                          mode: str = "image") -> tuple:
    """
    返回分析网格应居中的**物理点**（mm）。

    mode='image' ：图像身体区域（默认，合规）。
    mode='label' ：旧行为——调用方需另行给出标签掩膜，本函数不支持。
    """
    if mode != "image":
        raise ValueError("anchor_physical_point 只支持 mode='image'")
    try:
        m = body_mask_ct(ct)
        if m.sum() < MIN_BODY_VOXELS:
            raise ValueError("CT 身体掩膜过小")
        c_zyx = widest_slab_centroid(m)
    except Exception:
        if mr is None:
            raise
        c_zyx = widest_slab_centroid(body_mask_mr(mr))
    c_xyz = tuple(float(v) for v in c_zyx[::-1])           # (z,y,x) -> (x,y,z)
    return ct.TransformContinuousIndexToPhysicalPoint(c_xyz)
