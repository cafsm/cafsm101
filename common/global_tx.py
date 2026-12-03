# -*- coding: utf-8 -*-
"""
阶段 1 全局变换的**解析**存档：q = M @ p + b（物理 mm，CT 物理点 → MR 物理点）。

为什么要单独存解析形式
----------------------
`prepare_aligned.py` 原来只把全局变换栅格化成 `rigid_field/`，那是**有限域**位移场。
导出时 `vm_infer.export_from_flow` 拿它与局部位移复合，一旦 `p + u_local(p)`
越出 CT 网格，SimpleITK 在域外返回恒等映射，全局平移/旋转整项丢失
（2026-10-21 审查已在 025 与合成例复现）。

存下 (M, b) 后，导出端可以直接算 `T_global(p + u_local(p)) - p`，全域有效。

为什么用「探测点求解」而不是 tx.GetMatrix()
------------------------------------------
`register_global` 可能返回 CompositeTransform（内包 Euler/Affine），各类参数布局
不同。对仿射族变换，4 个不共面点的映射唯一确定 M、b；再用随机点回代校验，
校验不过就说明不是纯仿射（例如混进了位移场），直接报错而不是猜。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def affine_from_transform(tx: sitk.Transform) -> tuple[np.ndarray, np.ndarray]:
    probe = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0],
                      [0.0, 100.0, 0.0], [0.0, 0.0, 100.0]], dtype=np.float64)
    q = np.array([tx.TransformPoint(tuple(p)) for p in probe], dtype=np.float64)
    A = np.hstack([probe, np.ones((4, 1))])
    sol = np.linalg.solve(A, q)                     # 4×3，行 = [M; b]
    M, b = sol[:3].T, sol[3]

    rng = np.random.default_rng(0)
    test = rng.uniform(-2000, 2000, size=(32, 3))
    got = np.array([tx.TransformPoint(tuple(p)) for p in test])
    err = float(np.abs(got - (test @ M.T + b)).max())
    if err > 1e-6:
        raise ValueError(f"全局变换不是纯仿射（回代最大误差 {err:.3g} mm），"
                         f"不能按 q = M·p + b 解析复合")
    return M, b


def save_global_tx(tx: sitk.Transform, out_dir: Path, case: str,
                   mode: str = "", extra: dict | None = None) -> dict:
    """写 `{case}.tfm` 与 `{case}.json`（含 M、b）。返回 json 内容。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    M, b = affine_from_transform(tx)
    sitk.WriteTransform(tx, str(out_dir / f"{case}.tfm"))
    d = {
        "case": case,
        "mode": mode,
        "transform": tx.GetName(),
        "affine_matrix_rows": M.tolist(),
        "affine_offset": b.tolist(),
    }
    if extra:
        d.update(extra)
    (out_dir / f"{case}.json").write_text(
        json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
    return d


def load_global_tx(tx_dir: Path, case: str) -> tuple[np.ndarray, np.ndarray] | None:
    js = Path(tx_dir) / f"{case}.json"
    if not js.exists():
        return None
    d = json.loads(js.read_text(encoding="utf-8"))
    return (np.asarray(d["affine_matrix_rows"], dtype=np.float64),
            np.asarray(d["affine_offset"], dtype=np.float64))
