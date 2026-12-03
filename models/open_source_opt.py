# -*- coding: utf-8 -*-
"""
对**开源模型**的优化变体（不动官方源码）。

背景（实测证据，见 04_report/03_运行日志.md R-032）
---------------------------------------------------
官方 VxmDense 的 flow 头初始化为 `Normal(0, 1e-5)`，输出近零、且近似**空间均匀**。
在本项目的 150 轮预算内，它只长得出一个「全场恒定」的微小位移：

    B2（官方 VxmDense + NCC + 器官Dice，150 轮）预测场 |u| = 0.383 体素（p99 = max）
    本项目 FA350（自实现 + flow_scale=20）   预测场 |u| = 1.72 / 7.73 / 15.66 体素

⇒ 官方实现在**该预算**下基本退化成一个全局平移，验证分数 ≈ 纯全局对齐（B0）。
这与本项目 `vm_lib.UNet3D` 文档里记录的「血泪教训」是同一件事。

⚠️ 2026-10-13 修正（审查 §6.1）：**「放大初始化」≠「前向显式缩放」**
--------------------------------------------------------------
旧版把 flow 头初始化 std 直接设成 `0.02 * 20 = 0.4`，并在文档里声称它
"等价于 flow_scale=20"。**这个等价说明是错的**：虽然初始输出同为 0.4，
但 Adam / 梯度裁剪 / 权重衰减下的**后续优化轨迹不同**（梯度被放大 20 倍、
权重衰减作用在放大后的权重上）。审查方用单参数 Adam 复现：两者一步更新后
分别约为 0.420 与 0.401。

因此现在拆成两个**独立**参数：

    flow_init_std   仅决定 flow 头的初始化标准差（默认 0.02）
    flow_out_scale  **每一次前向**把 flow 输出乘上（默认 20.0，即本项目 flow_scale）

    build_vxmdense_scaled  → 初始化 0.02 + 前向 ×20   = **等价于本项目 flow_scale=20**
    build_vxmdense_reinit  → 初始化 0.4  + 前向 ×1    = 旧 B4「重初始化变体」（保留做消融）

⚠️ 2026-10-13 修正（审查 §6.2）：**构造函数不再重置全局 RNG**
----------------------------------------------------------
旧版 `build_vxmdense_scaled(seed=42)` 内部 `torch.manual_seed(42)`，会把调用方
（训练脚本）设好的 seed 冲掉，使"换个 seed 再跑"的实验实际仍用 42。
现在：默认 `seed=None` 不动全局 RNG；需要确定性的 flow 头初始化时，用**局部
Generator**，不污染全局随机流。

⚠️ 这是**训练层面的适配**，不是结构改动；官方 `voxelmorph/torch/networks.py`
一字未动。属于「适配本数据分布的组合设计」，报告里必须如实注明。
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.open_source_adapter import VxmDense, build_vxmdense  # noqa: E402

DEFAULT_FLOW_INIT_STD = 0.02
DEFAULT_FLOW_OUT_SCALE = 20.0

NOTE = (
    "官方 VxmDense（tag v0.2）结构不变，仅把 flow 头按本项目验证过的尺度处理"
    "（初始化 std=0.02，且**每次前向显式输出 ×20**，等价于本项目 flow_scale=20），"
    "以在本项目的训练预算内收敛。"
)


class VxmDenseScaled(VxmDense):
    """
    官方 VxmDense 的**子类**：结构逐层不变，只做两件事
      1) flow 头按 `flow_init_std` 重新初始化（bias=0）
      2) forward 里把 flow 输出乘 `flow_out_scale`（在积分**之前**，作用于速度场）

    forward 的其余部分逐行照抄官方 `networks.py:244-292`（tag v0.2 / commit a9204a0e），
    以保证除了上面两点外**行为完全一致**。
    """

    def __init__(self, inshape, *, flow_init_std: float = DEFAULT_FLOW_INIT_STD,
                 flow_out_scale: float = DEFAULT_FLOW_OUT_SCALE, **kw):
        super().__init__(inshape, **kw)
        self._flow_init_std = float(flow_init_std)
        self._flow_out_scale = float(flow_out_scale)
        nn.init.normal_(self.flow.weight, mean=0.0, std=self._flow_init_std)
        nn.init.zeros_(self.flow.bias)

    def forward(self, source, target, registration=False):        # noqa: D401
        x = torch.cat([source, target], dim=1)
        x = self.unet_model(x)

        # 唯一的结构外改动：显式输出缩放（速度场，作用于积分之前）
        flow_field = self.flow(x) * self._flow_out_scale

        pos_flow = flow_field
        if self.resize:
            pos_flow = self.resize(pos_flow)
        preint_flow = pos_flow
        neg_flow = -pos_flow if self.bidir else None

        if self.integrate:
            pos_flow = self.integrate(pos_flow)
            neg_flow = self.integrate(neg_flow) if self.bidir else None
            if self.fullsize:
                pos_flow = self.fullsize(pos_flow)
                neg_flow = self.fullsize(neg_flow) if self.bidir else None

        y_source = self.transformer(source, pos_flow)
        y_target = self.transformer(target, neg_flow) if self.bidir else None

        if not registration:
            return (y_source, y_target, preint_flow) if self.bidir else (y_source, preint_flow)
        return y_source, pos_flow


def _build(inshape, int_steps, flow_init_std, flow_out_scale, seed, kw) -> VxmDenseScaled:
    """公共构造：只在给定 seed 时用局部 Generator 重掷 flow 头，不动全局 RNG。"""
    model = build_vxmdense(tuple(inshape), int_steps=int_steps, **kw)
    # build_vxmdense 返回官方类；这里换成子类（结构字典完全相同）
    model.__class__ = VxmDenseScaled
    model._flow_init_std = float(flow_init_std)
    model._flow_out_scale = float(flow_out_scale)
    if seed is not None:
        # 用**局部 Generator**：给定 seed 时初始化可复现，且**不动全局 RNG**
        w = model.flow.weight
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        noise = torch.randn(w.shape, generator=g, dtype=w.dtype).to(w.device)
        with torch.no_grad():
            w.copy_(noise * float(flow_init_std))
            model.flow.bias.zero_()
    else:
        # 默认：走全局 RNG（由训练脚本在构造前统一 seed），初始化随训练 seed 而定
        nn.init.normal_(model.flow.weight, mean=0.0, std=float(flow_init_std))
        nn.init.zeros_(model.flow.bias)
    return model


def build_vxmdense_scaled(inshape=(96, 96, 96), int_steps: int = 0,
                          flow_init_std: float = DEFAULT_FLOW_INIT_STD,
                          flow_out_scale: float = DEFAULT_FLOW_OUT_SCALE,
                          seed: int | None = None, **kw) -> VxmDenseScaled:
    """官方 VxmDense 结构不变 + flow 头按**本项目 flow_scale 语义**处理。

    初始 std = flow_init_std，**每次前向**再乘 flow_out_scale。
    ⚠️ 不再重置全局 RNG（审查 §6.2）。
    """
    return _build(inshape, int_steps, flow_init_std, flow_out_scale, seed, kw)


def build_vxmdense_reinit(inshape=(96, 96, 96), int_steps: int = 0,
                          flow_init_std: float = DEFAULT_FLOW_INIT_STD,
                          flow_out_scale: float = DEFAULT_FLOW_OUT_SCALE,
                          seed: int | None = None, **kw) -> VxmDenseScaled:
    """旧 B4 的「重初始化变体」：把缩放**折进初始化 std**、前向不再缩放。

    保留它是为了做消融（审查要求把两者拆开并分别声明），
    **不能**再声称它等价于 flow_scale。
    """
    return _build(inshape, int_steps,
                  float(flow_init_std) * float(flow_out_scale), 1.0, seed, kw)
