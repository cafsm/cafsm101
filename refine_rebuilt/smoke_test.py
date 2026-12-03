# -*- coding: utf-8 -*-
"""
重建代码的合成数据自检（不需要比赛数据）。

验证三件事：
  1. instance_optimize 能估回已知平移；
  2. dense_multiscale 能进一步降低 MIND 且不越硬帽；
  3. ensemble_fields 能正确平均两个形变场。

运行： python refine_rebuilt/smoke_test.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))

import local_refine as LR  # noqa: E402
from models.vm_lib import MIND, mind_loss  # noqa: E402


def base_loss(ct, mr, flow):
    """显式算当前流的 MIND 损失（避免 steps=0 时返回 NaN）。"""
    with torch.no_grad():
        return float(mind_loss(ct, LR.warp(mr, flow), MIND()))


def sphere_volume(size=64, radius=18.0, center=None):
    D = H = W = size
    c = center or (D / 2, H / 2, W / 2)
    z, y, x = np.meshgrid(np.arange(D), np.arange(H), np.arange(W), indexing="ij")
    r = np.sqrt((z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2)
    v = np.clip((radius - r) / 2.0 + 0.5, 0.0, 1.0).astype(np.float32)
    # 加点纹理，避免 MIND 在均匀区退化
    tex = 0.15 * np.sin(x / 3.0) * np.cos(y / 4.0)
    return (v * (0.8 + tex)).astype(np.float32)


def test_instance_opt():
    size = 64
    shift = 2.0
    ct = sphere_volume(size)
    # mr[i] = ct[i - shift]  ⇒ 需要 flow = +shift 才能对齐
    mr = np.roll(ct, int(shift), axis=2)
    ctt = LR.to_tensor(ct)
    mrt = LR.to_tensor(mr)
    zero = torch.zeros(1, 3, size, size, size)
    loss0 = base_loss(ctt, mrt, zero)
    out, loss1 = LR.instance_optimize(ctt, mrt, zero, steps=300, lr=0.05,
                                      cap_vox=4.0, smooth_w=0.2)
    mask = ctt[0, 0] > 0.3                            # 只统计球体内，避开空背景稀释
    fx = float(out[0, 0][mask].mean())
    print(f"[1] IPO: loss {loss0:.5f} → {loss1:.5f}，"
          f"球内 x 平移 {fx:+.2f} vox（真值 {shift:+.2f}）")
    assert loss1 < loss0, "IPO 未降低 MIND"
    assert abs(fx - shift) < 0.8, f"平移估计偏差过大：{fx}"
    return True


def test_dense():
    size = 48
    ct = sphere_volume(size, radius=14)
    mr = np.roll(ct, 1, axis=1)          # y 方向错 1 体素
    ctt, mrt = LR.to_tensor(ct), LR.to_tensor(mr)
    zero = torch.zeros(1, 3, size, size, size)
    l0 = base_loss(ctt, mrt, zero)
    out = LR.dense_multiscale(ctt, mrt, zero, scales=(6, 12),
                              iters=80, cap_vox=3.0, lr=0.05)
    d = (out - zero).abs()
    l1 = base_loss(ctt, mrt, out)
    print(f"[2] DENSE: loss {l0:.5f} → {l1:.5f}，max|u|={float(d.max()):.2f} vox（帽 3.0）")
    assert l1 < l0, "稠密未降低 MIND"
    assert float(d.max()) <= 3.0001, "越过硬帽"
    return True


def test_rigid():
    S = 48
    z, y, x = np.meshgrid(np.arange(S), np.arange(S), np.arange(S), indexing="ij")
    probs = np.zeros((4, S, S, S), np.float32)
    for i, (cz, cy, cx, r) in enumerate(
            [(20, 20, 20, 7), (30, 26, 24, 5), (16, 30, 28, 5)], start=1):
        d = np.sqrt((z - cz) ** 2 + (y - cy) ** 2 + (x - cx) ** 2)
        probs[i] = np.clip((r - d) / 1.5 + 0.5, 0, 1)
    probs[0] = 1 - probs[1:].sum(0)
    ctp = torch.from_numpy(probs)[None]
    mt = torch.from_numpy(np.roll(probs, 1, axis=2))[None]     # MR 沿 y 错 1 体素
    zero = torch.zeros(1, 3, S, S, S)
    out, ang, tv = LR.rigid_6dof(zero, ctp, mt, steps=150)
    mask = ctp[0, 1:].sum(0) > 0.5
    ty = float(out[0, 1][mask].mean())
    print(f"[4] RIGID: 旋转 {ang:.2f}°，平移 {tv.round(2)}，"
          f"器官区 y 位移 {ty:+.2f} vox（真值 +1.00）")
    assert abs(ty - 1.0) < 0.3, f"刚体平移偏差过大：{ty}"
    return True


def test_ensemble():
    import SimpleITK as sitk
    tmp = Path(tempfile.mkdtemp(prefix="ens_"))
    a, b, o = tmp / "m1", tmp / "m2", tmp / "out"
    for d in (a, b, o):
        d.mkdir()
    size = (16, 16, 16)
    one = np.ones(size + (3,), dtype=np.float32)
    two = 3.0 * one
    for d, val in ((a, one), (b, two)):
        img = sitk.GetImageFromArray(val, isVector=True)
        sitk.WriteImage(img, str(d / "pair_001.nii.gz"))
    subprocess.run([sys.executable, str(_HERE / "ensemble_fields.py"),
                    "--dirs", f"{a},{b}", "--cases", "pair_001",
                    "--out", str(o)], check=True,
                   stdout=subprocess.DEVNULL)
    avg = sitk.GetArrayFromImage(sitk.ReadImage(str(o / "pair_001.nii.gz")))
    m = float(avg.mean())
    print(f"[3] ENSEMBLE: 平均后恒值 {m:.3f}（期望 2.000）")
    assert abs(m - 2.0) < 1e-4, "集成平均错误"
    return True


if __name__ == "__main__":
    print("=== 重建代码合成自检 ===")
    ok = test_instance_opt() and test_dense() and test_rigid() and test_ensemble()
    print("\n✅ 全部通过" if ok else "\n❌ 有失败项")
    sys.exit(0 if ok else 1)
