# -*- coding: utf-8 -*-
"""
【重建版】推理端局部精修的可复用内核。

⚠️ 来源说明
-----------
原 `local_refine.py` 存放在已删除的 `06_tmp/`，未随存档保留。
本文件是**按 03_过程文档 的记载重建**的实现，不是原件：

  34_实例优化_20261022.md   → MIND 实例优化：Adam lr=0.05、300 步、
                              |r| ≤ 2 体素(=8mm)、平滑项权重 1.0
  35_刚体精修_20261024.md   → 6 自由度刚体：soft-Dice 驱动、120 步、
                              |角度| ≤ 3°、|平移| ≤ 2 体素、之后补 100 步稠密 MIND
  45/46/49_*.md             → 多尺度稠密(控制网格 6/12/24/48)、硬帽 8 体素、
                              器官加权 MIND(λ0.5、膨胀 2 体素)、尾部 200 步

⚠️ 未在原数据上验证（数据与权重均已删除）。接口与 vm_lib / vm_infer 对齐，
   可用 smoke_test.py 在合成数据上自检。

约定
----
  · 分析网格：96³ @ 4mm，数组 (D,H,W)，来源 {case}_ct.npy / {case}_mr.npy
  · 位移场张量：(1,3,D,H,W)，通道顺序 (x,y,z)，单位**体素**
  · 导出用 vm_infer.export_from_flow，它吃 (D,H,W,3) 的 numpy
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_CODE = _HERE.parent
if str(_CODE) not in sys.path:
    sys.path.insert(0, str(_CODE))

from models.vm_lib import (  # noqa: E402
    MIND, base_grid, grad_smooth, load_geom, mind_loss, warp,
)

ORGANS = (1, 2, 3)
ORGAN_WEIGHTS = (1.0, 1.5, 1.5)     # 肝 / 脾 / 肾


# ==========================================================================
# 读写
# ==========================================================================
def load_case(analysis: Path, case: str):
    """读分析网格上的 CT/MR（未归一化反变换，直接使用缓存值）。"""
    ct = np.load(Path(analysis) / f"{case}_ct.npy").astype(np.float32)
    mr = np.load(Path(analysis) / f"{case}_mr.npy").astype(np.float32)
    geom = load_geom(analysis)[case]
    return ct, mr, geom


def to_tensor(vol: np.ndarray, device="cpu") -> torch.Tensor:
    """(D,H,W) → (1,1,D,H,W)。"""
    return torch.from_numpy(vol)[None, None].to(device)


def flow_to_tensor(flow_dhw3: np.ndarray, device="cpu") -> torch.Tensor:
    """(D,H,W,3) 且末维为 (x,y,z) → (1,3,D,H,W)。"""
    return torch.from_numpy(np.moveaxis(flow_dhw3, -1, 0))[None].to(device)


def flow_to_numpy(flow: torch.Tensor) -> np.ndarray:
    """(1,3,D,H,W) → (D,H,W,3)。"""
    return np.moveaxis(flow[0].detach().cpu().numpy(), 0, -1)


def load_prob(path: Path) -> np.ndarray:
    """
    读器官概率。兼容三种常见形状：
        (4,D,H,W) / (D,H,W,4) / (3,D,H,W)（无背景通道）
    返回 (4,D,H,W) 的 float32；缺背景通道时补 1-其余。
    """
    a = np.load(path).astype(np.float32)
    if a.shape[0] in (3, 4):
        p = a
    elif a.shape[-1] in (3, 4):
        p = np.moveaxis(a, -1, 0)
    else:
        raise ValueError(f"无法识别的概率形状 {a.shape}：{path}")
    if p.shape[0] == 3:
        bg = np.clip(1.0 - p.sum(axis=0, keepdims=True), 0.0, 1.0)
        p = np.concatenate([bg, p], axis=0)
    return p


# ==========================================================================
# 器官加权
# ==========================================================================
def organ_weight_map(prob: np.ndarray, dilate_vox: int = 2,
                     lam: float = 0.5, thr: float = 0.5,
                     device="cpu") -> torch.Tensor:
    """
    器官区膨胀 mask → 权重图：器官区=1，区外=lam。

    对应 49_夜班 的「器官加权 MIND（λ0.5，概率膨胀 2 体素）」：
    图像项只在器官附近全额生效，避免皮肤/背景主导相似度。
    """
    organ = prob[1:].max(axis=0)                       # (D,H,W)
    mask = torch.from_numpy((organ > thr).astype(np.float32))[None, None].to(device)
    if dilate_vox > 0:
        # 3D 最大池化即膨胀（半径 dilate_vox）
        k = 2 * dilate_vox + 1
        mask = -F.max_pool3d(-mask, kernel_size=k, stride=1, padding=dilate_vox)
    return 1.0 - (1.0 - lam) * (1.0 - mask)            # 区外为 lam


def weighted_mind_loss(ct, moved, mind: MIND, weight: torch.Tensor | None):
    """MIND 描述子 MSE，可逐体素加权。"""
    if weight is None:
        return mind_loss(ct, moved, mind)
    d = (mind(ct) - mind(moved)) ** 2
    d = d.mean(dim=1, keepdim=True)
    return (d * weight).sum() / (weight.sum() + 1e-6)


# ==========================================================================
# 1) 实例优化（MIND 残差，纯平移性质）
# ==========================================================================
def instance_optimize(ct, mr, flow0, steps: int = 300, lr: float = 0.05,
                      cap_vox: float = 2.0, smooth_w: float = 1.0,
                      weight: torch.Tensor | None = None,
                      mind: MIND | None = None, verbose: bool = False):
    """
    在给定流上再叠一个残差 r，使 MIND(CT, MR∘(flow0+r)) 变小。
    每步后硬裁剪 |r|。返回 (新流, 末步损失)。
    """
    m = mind or MIND()
    r = torch.zeros_like(flow0, requires_grad=True)
    opt = torch.optim.Adam([r], lr=lr)
    loss_val = float("nan")
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        moved = warp(mr, flow0 + r)
        loss = weighted_mind_loss(ct, moved, m, weight) + smooth_w * grad_smooth(r)
        loss.backward()
        opt.step()
        with torch.no_grad():
            r.clamp_(-cap_vox, cap_vox)
            loss_val = float(loss.detach())
        if verbose and (i % 50 == 0 or i == steps - 1):
            print(f"    IPO step {i:4d}  loss={loss_val:.6f}", flush=True)
    return (flow0 + r).detach(), loss_val


# ==========================================================================
# 2) 6 自由度刚体精修（soft-Dice 驱动）
# ==========================================================================
def _rot_mat(axis_angle: torch.Tensor) -> torch.Tensor:
    """Rodrigues：轴角(弧度, 3,) → 3x3 旋转阵。"""
    th = axis_angle.norm() + 1e-12
    k = axis_angle / th
    K = torch.zeros(3, 3, device=axis_angle.device)
    K[0, 1], K[0, 2] = -k[2], k[1]
    K[1, 0], K[1, 2] = k[2], -k[0]
    K[2, 0], K[2, 1] = -k[1], k[0]
    I = torch.eye(3, device=axis_angle.device)
    return I + torch.sin(th) * K + (1 - torch.cos(th)) * (K @ K)


def rigid_6dof(flow0, ct_prob, mr_prob, max_deg: float = 3.0,
               max_vox: float = 2.0, steps: int = 120, lr: float = 0.02,
               weights=ORGAN_WEIGHTS, verbose: bool = False):
    """
    在已有流上再叠一个小刚体（绕网格中心旋转 + 平移）。

        u_total(p) = R·(p + u(p) − c) + c + t − p

    只用器官概率的加权 soft-Dice 优化（MIND 估不出旋转，35_*.md §4.1）。
    返回 (新流, 估计的旋转角(度), 平移(体素))。
    """
    D, H, W = flow0.shape[-3:]
    device, dtype = flow0.device, flow0.dtype
    base = base_grid((D, H, W), device, dtype)                    # (1,3,D,H,W) 归一化
    # 归一化 → 体素坐标
    idx = torch.stack([
        (base[0, 0] + 1) * (W - 1) / 2,
        (base[0, 1] + 1) * (H - 1) / 2,
        (base[0, 2] + 1) * (D - 1) / 2,
    ])                                                            # (3,D,H,W)
    c = torch.tensor([(W - 1) / 2, (H - 1) / 2, (D - 1) / 2],
                     device=device, dtype=dtype).view(3, 1, 1, 1)

    aa = torch.zeros(3, device=device, dtype=dtype, requires_grad=True)
    tt = torch.zeros(3, device=device, dtype=dtype, requires_grad=True)
    opt = torch.optim.Adam([aa, tt], lr=lr)
    w = torch.tensor(weights, device=device, dtype=dtype).view(1, 3, 1, 1, 1)

    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        R = _rot_mat(aa)
        rel = idx - c                                         # (3,D,H,W)
        rot = (R @ rel.reshape(3, -1)).reshape(3, D, H, W) - rel
        rigid = (rot + tt.view(3, 1, 1, 1))[None]             # (1,3,D,H,W)
        total = flow0 + rigid
        moved = warp(mr_prob, total)                          # (1,4,D,H,W)
        # 加权 soft-Dice（对每个器官分别算，背景不参与）
        dice = 0.0
        for o in range(1, 4):
            a = ct_prob[:, o:o + 1]
            b = moved[:, o:o + 1]
            inter = (a * b).sum()
            dice = dice + w[:, o - 1:o] * (2 * inter + 1e-5) / (a.sum() + b.sum() + 1e-5)
        loss = 1.0 - dice.mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            aa.clamp_(-np.deg2rad(max_deg), np.deg2rad(max_deg))
            tt.clamp_(-max_vox, max_vox)
        if verbose and (i % 40 == 0 or i == steps - 1):
            print(f"    RIGID step {i:3d}  loss={float(loss):.6f}", flush=True)

    with torch.no_grad():
        R = _rot_mat(aa)
        rel = idx - c
        rot = (R @ rel.reshape(3, -1)).reshape(3, D, H, W) - rel
        rigid = (rot + tt.view(3, 1, 1, 1))[None]
        ang = float(torch.rad2deg(aa.norm()))
        tvec = tt.detach().cpu().numpy()
    return (flow0 + rigid).detach(), ang, tvec


# ==========================================================================
# 3) 多尺度稠密精修（控制网格 6/12/24/48）
# ==========================================================================
def _upsample_coef(coef: torch.Tensor, size) -> torch.Tensor:
    """(1,3,s,s,s) 控制点系数 → (1,3,D,H,W)，三线性。"""
    return F.interpolate(coef, size=size, mode="trilinear", align_corners=True)


def dense_multiscale(ct, mr, flow0, scales=(6, 12, 24, 48), iters: int = 150,
                     cap_vox: float = 8.0, lr: float = 0.05,
                     weight: torch.Tensor | None = None,
                     smooth_w: float = 0.0, mind: MIND | None = None,
                     verbose: bool = False):
    """
    逐级加密控制网格，每一级把「上一级结果 + 本级残差」复合后再优化。

    scale 越大 → 控制点越密 → 能表达越细的形变。
    复合残差整体硬裁剪到 cap_vox（文档：硬帽 8 体素）。
    """
    m = mind or MIND()
    size = tuple(flow0.shape[-3:])
    total = flow0.clone()
    for s in scales:
        coef = torch.zeros(1, 3, s, s, s, device=flow0.device, dtype=flow0.dtype)
        coef.requires_grad_(True)
        opt = torch.optim.Adam([coef], lr=lr)
        for i in range(iters):
            opt.zero_grad(set_to_none=True)
            res = _upsample_coef(coef, size)
            cand = total + res
            # 复合残差硬帽（相对初始流的部分才裁剪）
            excess = (cand - flow0).abs().max()
            if excess > cap_vox:
                cand = flow0 + (cand - flow0) * (cap_vox / excess)
            moved = warp(mr, cand)
            loss = weighted_mind_loss(ct, moved, m, weight)
            if smooth_w > 0:
                loss = loss + smooth_w * grad_smooth(res)
            loss.backward()
            opt.step()
        with torch.no_grad():
            total = total + _upsample_coef(coef.detach(), size)
            excess = (total - flow0).abs().max()
            if excess > cap_vox:
                total = flow0 + (total - flow0) * (cap_vox / excess)
        if verbose:
            print(f"    DENSE scale={s:2d}  loss={float(loss):.6f}  "
                  f"max|res|={float(excess):.2f}vox", flush=True)
    return total.detach()


# ==========================================================================
# 4) 尾部收尾 MIND
# ==========================================================================
def tail_mind(ct, mr, flow0, steps: int = 200, lr: float = 0.02,
              cap_vox: float = 1.0, weight: torch.Tensor | None = None,
              verbose: bool = False):
    """稠密之后的短 MIND 收尾（文档：200 步，器官加权）。"""
    return instance_optimize(ct, mr, flow0, steps=steps, lr=lr,
                             cap_vox=cap_vox, smooth_w=0.5,
                             weight=weight, verbose=verbose)
