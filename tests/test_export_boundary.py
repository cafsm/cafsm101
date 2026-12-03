# -*- coding: utf-8 -*-
"""
导出端边界复合回归测试（2026-10-21 修复的守卫）。

覆盖 GPT 审查要求「零流测试不够」的几项：
  1. 非零局部位移 + 大全局平移 + 旋转/仿射
  2. 非单位 spacing、非单位 direction
  3. 跨边界点：局部位移把采样点推出 CT 网格
  4. 域内体素：新旧两种导出必须一致（修复不应改变内部）

运行：
    python -m pytest tests/test_export_boundary.py -q
或直接：
    python tests/test_export_boundary.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "02_code"))

from models.vm_infer import export_from_flow  # noqa: E402

CASE = "pair_synth"


def _build_workspace(tmp: Path, M: np.ndarray, b: np.ndarray,
                     spacing=(2.0, 3.0, 5.0), size=(10, 9, 8),
                     origin=(11.0, -13.0, 20.0),
                     direction=(-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0)):
    """造一个最小 aligned 目录：ct / rigid_field（旧法用）/ global_tx（新法用）。"""
    ct = sitk.Image([int(v) for v in size], sitk.sitkFloat32)
    ct.SetSpacing(spacing)
    ct.SetOrigin(origin)
    ct.SetDirection(direction)
    (tmp / "ct").mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(ct, str(tmp / "ct" / f"{CASE}.nii.gz"))

    # 解析全局变换 → 同时栅格化成旧 rigid_field
    tx = sitk.AffineTransform(3)
    tx.SetMatrix([float(v) for v in M.reshape(-1)])
    tx.SetTranslation([float(v) for v in b])
    (tmp / "rigid_field").mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(
        sitk.TransformToDisplacementField(
            tx, sitk.sitkVectorFloat32, ct.GetSize(), ct.GetOrigin(),
            ct.GetSpacing(), ct.GetDirection()),
        str(tmp / "rigid_field" / f"{CASE}.nii.gz"))

    (tmp / "global_tx").mkdir(parents=True, exist_ok=True)
    (tmp / "global_tx" / f"{CASE}.json").write_text(json.dumps({
        "case": CASE, "mode": "synthetic",
        "affine_matrix_rows": M.tolist(), "affine_offset": b.tolist(),
    }), encoding="utf-8")

    geom = dict(size=list(size), origin=list(origin), spacing=list(spacing),
                direction=list(direction))
    return ct, geom


def _expected_field(ct: sitk.Image, flow: np.ndarray, geom: dict,
                    M: np.ndarray, b: np.ndarray) -> np.ndarray:
    """独立实现的真值：D(p) = M(p + u(p)) + b - p，逐体素（不依赖被测代码）。"""
    size = ct.GetSize()
    sp = np.asarray(ct.GetSpacing())
    org = np.asarray(ct.GetOrigin())
    D = np.asarray(ct.GetDirection()).reshape(3, 3)
    u_mm = flow * sp.reshape(1, 1, 1, 3)
    u_mm = np.einsum("ij,zyxj->zyxi", D, u_mm)          # 体素→物理
    K, J, I = np.meshgrid(np.arange(size[2]), np.arange(size[1]),
                          np.arange(size[0]), indexing="ij")
    p = org + np.stack([I * sp[0], J * sp[1], K * sp[2]], -1) @ D.T
    q = p + u_mm
    return ((q @ M.T + b) - p).astype(np.float32)


def test_global_boundary_composition():
    rng = np.random.default_rng(7)
    # 大平移 + 旋转 + 轻微缩放/剪切（仿射族，含反向旋转）
    A = rng.normal(size=(3, 3)) * 0.05
    M = np.eye(3) + A + np.diag([1.03, 0.97, 1.01])
    b = np.array([100.0, -60.0, 250.0])
    flow = rng.normal(size=(8, 9, 10, 3)).astype(np.float32) * 2.0   # 非零局部位移

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        ct, geom = _build_workspace(tmp, M, b)

        export_from_flow(CASE, flow, geom, tmp, tmp / "out_new", method="global_tx")
        new = sitk.GetArrayFromImage(
            sitk.ReadImage(str(tmp / "out_new" / f"{CASE}.nii.gz"))).astype(np.float64)
        export_from_flow(CASE, flow, geom, tmp, tmp / "out_old", method="rigid")
        old = sitk.GetArrayFromImage(
            sitk.ReadImage(str(tmp / "out_old" / f"{CASE}.nii.gz"))).astype(np.float64)

    exp = _expected_field(ct, flow, geom, M, b).astype(np.float64)

    # 1) 新实现必须等于解析真值（全网格，含边界）
    err_new = np.abs(new - exp).max()
    assert err_new < 1e-3, f"解析复合与真值不符：最大误差 {err_new:.4g} mm"

    # 2) 旧实现必须在越界处出错（这个测试是修复的动机，不允许静默通过）
    err_old = np.linalg.norm(old - exp, axis=-1).max()
    assert err_old > 10.0, (
        f"旧实现竟然没出错（最大误差 {err_old:.3g} mm）——"
        f"合成参数没覆盖到边界失效场景，测试无效")

    # 3) 域内体素新旧一致：修复只应影响越界点
    sp = np.asarray(ct.GetSpacing())
    size = ct.GetSize()
    D = np.asarray(ct.GetDirection()).reshape(3, 3)
    K, J, I = np.meshgrid(np.arange(size[2]), np.arange(size[1]),
                          np.arange(size[0]), indexing="ij")
    p = np.asarray(ct.GetOrigin()) + np.stack(
        [I * sp[0], J * sp[1], K * sp[2]], -1) @ D.T
    u = np.einsum("ij,zyxj->zyxi", D, flow * sp.reshape(1, 1, 1, 3))
    q = p + u
    inside = np.ones(q.shape[:3], bool)
    for ax in range(3):
        coord = q[..., ax]
        # 体素中心 ± 半体素 仍在 [0, n-1]
        lo, hi = 0.0, float(size[ax] - 1)
        # 物理坐标按 direction 反解到索引轴（direction 为 ±单位/正交时足够）
        idx_ax = (q - np.asarray(ct.GetOrigin())) @ D[:, ax] / sp[ax]
        inside &= (idx_ax >= lo) & (idx_ax <= hi)
    diff = np.linalg.norm(new - old, axis=-1)
    if inside.any():
        assert diff[inside].max() < 1e-2, (
            f"域内新旧导出不一致（最大 {diff[inside].max():.4g} mm），"
            f"修复波及了不该变的体素")
    print(f"[test] 新误差 {err_new:.2e} mm | 旧误差 {err_old:.1f} mm | "
          f"域内 {inside.mean():.0%} 体素新旧一致")


def test_real_025_boundary_point():
    """
    真实 025 的已知坏点（ct 索引 279,186,44，CT 最后一层）：
    修复后的位移应 ≈ T_global(p + u_local) - p ≈ 1100 mm 量级，
    而不是首日包里的 1.2/-2.0/5.1 mm。
    """
    audit = ROOT / "06_tmp/audit_20261021/actual_boundary_members_025.json"
    tx_json = ROOT / "06_tmp/testset_20261020/global_tx/pair_025.json"
    if not audit.exists() or not tx_json.exists():
        print("[test] 跳过：缺 025 审计数据或恢复出的全局变换")
        return
    d = json.loads(audit.read_text(encoding="utf-8"))
    tx = json.loads(tx_json.read_text(encoding="utf-8"))
    M = np.asarray(tx["affine_matrix_rows"])
    b = np.asarray(tx["affine_offset"])

    p = np.asarray(d["physical_lps"], dtype=np.float64)
    # 旧包的场在坏点处只剩局部位移（全局项丢失）⇒ 用它反推 u_local
    u_local = np.asarray(d["final_displacement"], dtype=np.float64)
    old_global = (M @ p + b) - p
    rec_rigid = np.asarray(d["rigid_displacement"], dtype=np.float64)
    assert np.abs(old_global - rec_rigid).max() < 0.5, (
        f"恢复的全局变换与审计记录的刚性位移不符：{old_global} vs {rec_rigid}")

    new_disp = (M @ (p + u_local) + b) - p
    moved = p + new_disp
    sp = np.array([1.0, 1.0, 3.0])  # 025 的 spacing 用原点/索引反推较繁琐，只报量级
    assert np.linalg.norm(new_disp) > 500, (
        f"修复后该点位移仍只有 {np.linalg.norm(new_disp):.1f} mm —— 全局项没恢复")
    print(f"[test] 025 坏点：旧 {np.linalg.norm(u_local):.1f} mm → "
          f"新 {np.linalg.norm(new_disp):.1f} mm；"
          f"p+新位移 z={moved[2]:.1f}（CT 最高层物理 z≈{p[2]:.1f}）")


if __name__ == "__main__":
    test_global_boundary_composition()
    test_real_025_boundary_point()
    print("[OK] 全部通过")
