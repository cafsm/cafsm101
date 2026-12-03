# -*- coding: utf-8 -*-
"""
开源 VoxelMorph 适配层（来源可追溯）。

来源
----
    项目 : voxelmorph/voxelmorph（官方）
    许可 : Apache-2.0
    tag  : v0.2  commit a9204a0e2be6fc9d870c4cbfbd1198419d950806
    落地 : 02_code/third_party/voxelmorph_v0.2/（源码原样保存，未改动）
    URL  : https://github.com/voxelmorph/voxelmorph

为什么用 tag v0.2 而不是 dev
---------------------------
    dev 分支（含 v0.3）已重构成 `voxelmorph/nn/` 布局，**强依赖第三方包
    neurite**，且 `nn/losses.py` 的 NCC/MSE 等已被弃用（直接抛
    NotImplementedError）。tag v0.2 是论文所述、**自包含的纯 PyTorch 实现**
    （voxelmorph/torch/{layers,losses,networks}.py），无需 neurite / skimage /
    pystrum，最省依赖、最可复现。

关于 shim
--------
    官方 `voxelmorph/__init__.py` 会 `import neurite` 与
    `from .py.utils import default_unet_features`，后者又依赖 skimage / pystrum。
    这些只在包级加载时才需要；`voxelmorph/torch/*` 三个文件本身是纯 torch。
    因此这里注册一个**最小包桩**（只补 `default_unet_features`，函数体照抄官方
    `py/utils.py:15-20` 原样），让官方文件**原样执行**，不修改任何官方源码，
    也不引入 neurite。

约定一致性
----------
    官方 `SpatialTransformer` 做的是 `y = x(p + flow(p))`，与本项目
    `02_code/README.md` 第 4 节、`vm_lib.warp` 的方向**完全一致**。
    flow 单位同为**体素**；导出成 mm 仍走 `vm_infer.flow_np_to_sitk`。

注意：本项目**没有**使用任何 VoxelMorph 的医学预训练权重；
以下网络一律**随机初始化**、仅用主办方数据训练（合规）。
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

VENDOR = Path(__file__).resolve().parents[1] / "third_party" / "voxelmorph_v0.2"
VXM_PKG = VENDOR / "voxelmorph"

SOURCE = {
    "repo": "https://github.com/voxelmorph/voxelmorph",
    "tag": "v0.2",
    "commit": "a9204a0e2be6fc9d870c4cbfbd1198419d950806",
    "license": "Apache-2.0",
    "local_path": "02_code/third_party/voxelmorph_v0.2",
}

# 本项目与开源实现的对照说明（技术报告用）
RELATION = (
    "本项目的 vm_lib.UNet3D 是自行实现的 VoxelMorph 风格 3D U-Net，"
    "**并非**官方 VoxelMorph 工程。开源基线改用本适配层加载的官方 "
    "voxelmorph/torch/{layers,losses,networks}.py（tag v0.2）原样实现。"
)


def _install_stub() -> types.ModuleType:
    """注册最小 voxelmorph 包桩，使官方 voxelmorph/torch/* 可被原样导入。"""
    if "voxelmorph" in sys.modules:
        return sys.modules["voxelmorph"]
    if not VXM_PKG.is_dir():
        raise FileNotFoundError(
            f"未找到官方源码目录 {VXM_PKG}；请先落盘 tag v0.2 的源码。")
    stub = types.ModuleType("voxelmorph")
    stub.__path__ = [str(VXM_PKG)]                 # 让 voxelmorph.torch 可被找到
    stub.__file__ = str(VXM_PKG / "__init__.py")

    def default_unet_features():
        # 官方 voxelmorph/py/utils.py:15-20 原样照抄
        return [[16, 32, 32, 32], [32, 32, 32, 32, 32, 16, 16]]

    stub.default_unet_features = default_unet_features
    sys.modules["voxelmorph"] = stub
    return stub


def _patch_py311_compat() -> None:
    """
    官方 v0.2 `torch/modelio.py:14` 用 `inspect.getargspec`，该函数在
    Python 3.11 已被移除。这里用 `getfullargspec` 做一个**等价**回填，
    不改动官方源码（源码保持与 pinned commit 逐字节一致）。
    """
    import inspect
    if not hasattr(inspect, "getargspec"):
        def getargspec(func):
            spec = inspect.getfullargspec(func)
            return spec.args, spec.varargs, spec.varkw, spec.defaults
        inspect.getargspec = getargspec        # type: ignore[attr-defined]


_patch_py311_compat()
_install_stub()

from voxelmorph.torch import layers as vxm_layers        # noqa: E402
from voxelmorph.torch import losses as vxm_losses        # noqa: E402
from voxelmorph.torch import networks as vxm_networks    # noqa: E402

# 官方组件直通
SpatialTransformer = vxm_layers.SpatialTransformer
VecInt = vxm_layers.VecInt
ResizeTransform = vxm_layers.ResizeTransform
Unet = vxm_networks.Unet
VxmDense = vxm_networks.VxmDense
NCC = vxm_losses.NCC
MSE = vxm_losses.MSE
Dice = vxm_losses.Dice
Grad = vxm_losses.Grad

__all__ = [
    "SOURCE", "RELATION", "VENDOR", "FLOW_ORDER_NOTE",
    "SpatialTransformer", "VecInt", "ResizeTransform", "Unet", "VxmDense",
    "NCC", "MSE", "Dice", "Grad",
    "build_vxmdense", "warp_vox", "vxm_flow_to_project",
    "SpatialTransformerEx", "set_padding_mode",
]

# 🔴 分量顺序差异（实测判别，见 02_code/eval/check_field_geometry.py 第 7 节）
FLOW_ORDER_NOTE = (
    "官方 VoxelMorph 的 flow 分量顺序为 (D,H,W) = (z,y,x)；本项目为 "
    "(W,H,D) = (x,y,z)。二者**恰好相反**，对接时必须翻转折分量。"
)


class SpatialTransformerEx(vxm_layers.SpatialTransformer):
    """
    官方 SpatialTransformer 的**子类**，只多一个 `padding_mode`。

    官方实现 `grid_sample(..., align_corners=True, mode=self.mode)` 未传
    padding_mode ⇒ PyTorch 默认 'zeros'；本项目 `vm_lib.warp` 用 'border'。
    受控对照要求边界条件统一（审查 §6.2），所以这里提供一个可切换版本，
    **不改官方源码**（官方 layers.py 保持与 pinned commit 逐字节一致）。
    """

    def __init__(self, size, mode: str = "bilinear", padding_mode: str = "zeros"):
        super().__init__(size, mode=mode)
        self.padding_mode = padding_mode

    def forward(self, src, flow):
        import torch.nn.functional as nnf
        new_locs = self.grid + flow
        shape = flow.shape[2:]
        for i in range(len(shape)):
            new_locs[:, i, ...] = 2 * (new_locs[:, i, ...] / (shape[i] - 1) - 0.5)
        if len(shape) == 3:
            new_locs = new_locs.permute(0, 2, 3, 4, 1)
            new_locs = new_locs[..., [2, 1, 0]]
        else:
            new_locs = new_locs.permute(0, 2, 3, 1)
            new_locs = new_locs[..., [1, 0]]
        return nnf.grid_sample(src, new_locs, align_corners=True, mode=self.mode,
                               padding_mode=self.padding_mode)


def set_padding_mode(model, padding_mode: str) -> None:
    """把（官方）模型里所有 SpatialTransformer 换成指定边界填充的版本。

    覆盖 `model.transformer` 与（有 int_steps 时）`model.integrate.transformer`。
    """
    model.transformer = SpatialTransformerEx(tuple(model.transformer.grid.shape[2:]),
                                             mode=model.transformer.mode,
                                             padding_mode=padding_mode)
    integ = getattr(model, "integrate", None)
    if integ is not None and hasattr(integ, "transformer"):
        inner = integ.transformer
        integ.transformer = SpatialTransformerEx(tuple(inner.grid.shape[2:]),
                                                 mode=inner.mode,
                                                 padding_mode=padding_mode)


def build_vxmdense(inshape=(96, 96, 96), int_steps: int = 7,
                   int_downsize: int = 2, nb_unet_features=None,
                   nb_unet_levels=None, unet_feat_mult: int = 1,
                   nb_unet_conv_per_level: int = 1,
                   src_feats: int = 1, trg_feats: int = 1,
                   pad_mode: str = "zeros") -> "VxmDense":
    """
    按官方默认配置构建 VxmDense（3D，单通道 src/trg）。

    ⚠️ 注意 int_steps 默认 7（微分同胚积分），与项目自实现 `int_steps=0` 不同；
    对照实验里要**显式声明**，不要混用。

    pad_mode: 官方默认 'zeros'；设 'border' 可与本项目 warp 统一边界条件。
    """
    m = VxmDense(
        inshape=inshape,
        nb_unet_features=nb_unet_features,
        nb_unet_levels=nb_unet_levels,
        unet_feat_mult=unet_feat_mult,
        nb_unet_conv_per_level=nb_unet_conv_per_level,
        int_steps=int_steps,
        int_downsize=int_downsize,
        bidir=False,
        use_probs=False,
        src_feats=src_feats,
        trg_feats=trg_feats,
    )
    if pad_mode != "zeros":
        set_padding_mode(m, pad_mode)
    return m


def warp_vox(inshape, moving, flow_vox):
    """
    用官方 SpatialTransformer 把 moving 按体素位移场 warp。

    ⚠️ 传入的 flow_vox 必须是**官方 (D,H,W) 分量序**；若手头是本项目 (x,y,z) 序，
    先用 `vxm_flow_to_project(..., inverse=True)` 换过来。
    """
    st = SpatialTransformer(tuple(inshape))
    st.to(moving.device)
    return st(moving, flow_vox)


def vxm_flow_to_project(flow, inverse: bool = False):
    """
    官方 VoxelMorph 分量序 (D,H,W) ↔ 本项目分量序 (W,H,D)。

    因为只是**分量整体反转**（[0,1,2] ↔ [2,1,0]，中间通道不变），正反变换相同。

    实测判别（单亮体素 + 已知位移，见 check_field_geometry.py 第 7 节）：
        官方 flow 通道0 作用于 D 轴；本项目 flow 通道0 作用于 W 轴。
    """
    import torch
    return torch.flip(flow, dims=[1])
