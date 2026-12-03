# -*- coding: utf-8 -*-
"""
形变配准网络的核心组件：U-Net、可微 warp、损失、数据集。

约定（与 02_code/README.md 第 4 节一致）
--------------------------------------
    warped_MR(p) = MR(p + phi(p))        phi 指向「MR 中与 CT 体素 p 对应的位置」
    网络内部 phi 以**体素**为单位；导出时乘 spacing 换成**物理 mm**。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ORGANS = (1, 2, 3)          # 肝 / 脾 / 肾


# ==========================================================================
# 可微 warp
# ==========================================================================
def base_grid(size, device, dtype=torch.float32):
    """返回 (1,3,D,H,W) 的归一化基准网格，通道顺序为 (x, y, z)。"""
    D, H, W = size
    z, y, x = torch.meshgrid(
        torch.arange(D, device=device, dtype=dtype),
        torch.arange(H, device=device, dtype=dtype),
        torch.arange(W, device=device, dtype=dtype),
        indexing="ij",
    )
    gx = 2.0 * x / (W - 1) - 1.0
    gy = 2.0 * y / (H - 1) - 1.0
    gz = 2.0 * z / (D - 1) - 1.0
    return torch.stack([gx, gy, gz], dim=0).unsqueeze(0)


# 边界填充模式：项目默认 'border'，官方 VoxelMorph 用 'zeros'。
# 受控对照实验里两边必须统一（审查 §6.2），用 set_padding_mode() 切换。
PADDING_MODE = "border"


def set_padding_mode(mode: str) -> None:
    """全局切换本项目 warp 的边界填充（'border' 或 'zeros'）。"""
    global PADDING_MODE
    if mode not in ("border", "zeros"):
        raise ValueError(f"不支持的 padding_mode: {mode}")
    PADDING_MODE = mode


def warp(img: torch.Tensor, flow_vox: torch.Tensor,
         mode: str = "bilinear", padding_mode: str | None = None) -> torch.Tensor:
    """
    img: (B,C,D,H,W)；flow_vox: (B,3,D,H,W)，通道 (x,y,z)，单位=体素。
    返回 img(p + flow(p))。

    padding_mode 默认取模块级 PADDING_MODE（'border'）。
    """
    D, H, W = img.shape[-3:]
    base = base_grid((D, H, W), img.device, img.dtype)
    scale = torch.tensor([2.0 / (W - 1), 2.0 / (H - 1), 2.0 / (D - 1)],
                         device=img.device, dtype=img.dtype).view(1, 3, 1, 1, 1)
    grid = (base + flow_vox * scale).permute(0, 2, 3, 4, 1)      # (B,D,H,W,3)
    return F.grid_sample(img, grid, mode=mode,
                         padding_mode=padding_mode or PADDING_MODE,
                         align_corners=True)


def flow_to_mm(flow_vox: torch.Tensor, spacing: float) -> torch.Tensor:
    return flow_vox * spacing


# ==========================================================================
# 网络
# ==========================================================================
class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(cin, cout, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet3D(nn.Module):
    """
    VoxelMorph 风格 U-Net：2 通道输入（CT, MR）→ 3 通道位移场（体素单位）。

    int_steps > 0 时启用 scaling-and-squaring，使形变场平滑可逆（微分同胚近似）。
    """

    def __init__(self, in_ch: int = 2, enc=(16, 32, 32, 32),
                 dec=(32, 32, 32, 32, 16), int_steps: int = 0):
        super().__init__()
        self.int_steps = int_steps
        e0, e1, e2, e3 = enc
        d3, d2, d1, d0, dflow = dec

        self.down0 = ConvBlock(in_ch, e0)
        self.down1 = ConvBlock(e0, e1)
        self.down2 = ConvBlock(e1, e2)
        self.down3 = ConvBlock(e2, e3)

        self.pool = nn.AvgPool3d(2, 2)
        self.up = nn.Upsample(scale_factor=2, mode="trilinear", align_corners=True)

        self.up3 = ConvBlock(e3 + e2, d3)
        self.up2 = ConvBlock(d3 + e1, d2)
        self.up1 = ConvBlock(d2 + e0, d1)
        self.up0 = ConvBlock(d1 + e0, d0)
        self.flow = nn.Conv3d(d0, 3, 3, padding=1)

        # ⚠️ 血泪教训（两次踩坑）：
        # 1) 先把末层初始化成 std=1e-5（想让训练从「零位移」起步，恰好等于刚性基线）
        #    → 输出恒为 0，Adam 每步只挪 lr 那么点，几千步内根本长不起来。
        # 2) 改成 std=0.03 也没用：卷积输出的**天然量级**只有 ~0.02 体素
        #    （输入激活本身就小），而我们需要的是「几十体素」。
        # 根因是尺度差了三个数量级。
        # ⇒ 解法：网络只输出**归一化量**（O(1) 的自然量级），再乘固定幅度
        #    flow_scale。这样权重梯度不再被 1e-5 级别的输出压扁。
        nn.init.normal_(self.flow.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.flow.bias)
        self.flow_scale = 20.0          # 位移最大量级（体素）

    def forward(self, x):
        x0 = self.down0(x)
        x1 = self.down1(self.pool(x0))
        x2 = self.down2(self.pool(x1))
        x3 = self.down3(self.pool(x2))

        y2 = self.up3(torch.cat([self.up(x3), x2], dim=1))
        y1 = self.up2(torch.cat([self.up(y2), x1], dim=1))
        y0 = self.up1(torch.cat([self.up(y1), x0], dim=1))
        z0 = self.up0(torch.cat([y0, x0], dim=1))

        flow = self.flow(z0) * self.flow_scale
        if self.int_steps > 0:
            flow = integrate_flow(flow, self.int_steps)
        return flow


def integrate_flow(flow: torch.Tensor, steps: int) -> torch.Tensor:
    """scaling and squaring：把位移场积分成微分同胚（VoxelMorph 做法）。"""
    flow = flow / (2 ** steps)
    for _ in range(steps):
        flow = flow + warp(flow, flow)
    return flow


# ==========================================================================
# 损失
# ==========================================================================
def one_hot(lab: torch.Tensor, n: int = 4) -> torch.Tensor:
    """lab: (B,1,D,H,W) 或 (B,D,H,W) 整数 → (B,n,D,H,W) one-hot。"""
    if lab.dim() == 5:
        lab = lab[:, 0]
    lab = lab.long().clamp(0, n - 1)
    return F.one_hot(lab, n).permute(0, 4, 1, 2, 3).float()


def soft_dice(pred_onehot: torch.Tensor, target_onehot: torch.Tensor,
              weights=(1.0, 1.0, 1.0), eps: float = 1e-5) -> torch.Tensor:
    """pred/target: (B,4,D,H,W)，通道 0 为背景。只对器官 1-3 计分，可加权。"""
    num = 2.0 * (pred_onehot * target_onehot).sum(dim=(0, 2, 3, 4)) + eps
    den = pred_onehot.sum(dim=(0, 2, 3, 4)) + target_onehot.sum(dim=(0, 2, 3, 4)) + eps
    dice = num / den                                     # (4,)
    w = torch.tensor([0.0, *weights], device=dice.device, dtype=dice.dtype)
    return (dice * w).sum() / w.sum().clamp(min=1e-6)


def gaussian_kernel3d(radius: int, sigma: float, device, dtype) -> torch.Tensor:
    size = 2 * radius + 1
    ax = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    k = g[:, None, None] * g[None, :, None] * g[None, None, :]
    return k[None, None]


class MIND(nn.Module):
    """
    模态无关邻域描述子（MIND-SSC）。

    为什么需要它：CT 与 MR 的**强度没有单调关系**，原始强度相似度
    （MSE / NCC）跨模态基本失效 —— 实测本数据上局部 NCC 仅 0.04~0.08。
    MIND 描述的是「体素与其邻域的**自相似结构**」，这种结构在两种模态间
    是保持的，因此是 CT-MR 配准的标准相似度（Heinrich et al. 2012）。

    输出 6 通道（±x/±y/±z 六个邻域方向）。
    """

    def __init__(self, dilation: int = 2, radius: int = 1, sigma: float = 0.5):
        super().__init__()
        self.dilation = dilation
        self.radius = radius
        self.sigma = sigma

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d, r = self.dilation, self.radius
        k = gaussian_kernel3d(r, self.sigma, x.device, x.dtype)
        offs = [(d, 0, 0), (-d, 0, 0), (0, d, 0),
                (0, -d, 0), (0, 0, d), (0, 0, -d)]
        feats = []
        for off in offs:
            shifted = torch.roll(x, shifts=off, dims=(2, 3, 4))
            diff = (x - shifted) ** 2
            feats.append(F.conv3d(diff, k, padding=r))
        f = torch.cat(feats, dim=1)
        v = f.mean(dim=1, keepdim=True) + 1e-5
        return torch.exp(-f / v)


def mind_loss(a: torch.Tensor, b: torch.Tensor, mind: MIND) -> torch.Tensor:
    """两个单通道体积的 MIND 描述子 MSE（越小越像）。"""
    return F.mse_loss(mind(a), mind(b))


def ncc_loss(a: torch.Tensor, b: torch.Tensor, win: int = 9) -> torch.Tensor:
    """局部归一化互相关损失（跨模态比 MSE 稳）。"""
    pad = win // 2
    kernel = torch.ones(1, 1, win, win, win, device=a.device, dtype=a.dtype) / win ** 3
    ch = a.shape[1]
    k = kernel.repeat(ch, 1, 1, 1, 1)
    padf = (pad, pad, pad, pad, pad, pad)

    def avg(t):
        return F.conv3d(F.pad(t, padf, mode="replicate"), k, groups=ch)

    a_m, b_m = avg(a), avg(b)
    a2, b2 = avg(a * a), avg(b * b)
    ab = avg(a * b)
    cov = ab - a_m * b_m
    va = (a2 - a_m * a_m).clamp(min=0)
    vb = (b2 - b_m * b_m).clamp(min=0)
    cc = cov ** 2 / (va * vb + 1e-5)
    return 1.0 - cc.mean()


def grad_smooth(flow: torch.Tensor) -> torch.Tensor:
    """位移场一阶差分 L2（体素单位）。"""
    dz = flow[:, :, 1:] - flow[:, :, :-1]
    dy = flow[:, :, :, 1:] - flow[:, :, :, :-1]
    dx = flow[:, :, :, :, 1:] - flow[:, :, :, :, :-1]
    return (dz.abs().mean() + dy.abs().mean() + dx.abs().mean()) / 3.0


def bend_energy(flow: torch.Tensor) -> torch.Tensor:
    """二阶平滑（对细小结构保护更好）。"""
    e = 0.0
    for dim in (2, 3, 4):
        d = flow.diff(dim=dim, n=2)
        e = e + d.abs().mean()
    return e / 3.0


# ==========================================================================
# 数据集
# ==========================================================================
class AlignedPairDataset(torch.utils.data.Dataset):
    """
    读 `01_data/analysis/*.npy`。每个 __getitem__ 返回一对体积，
    并对 **浮动侧（MR）** 施加随机形变增广。

    为什么只增广浮动侧：真实残差错位幅度有限，增广制造更难的样本，
    让网络见过更大的错位；固定侧（CT）不动，Dice 监督因此始终成立。
    """

    def __init__(self, cases, root: Path, aug: bool = True,
                 aug_affine: float = 1.0, aug_elastic: float = 1.0,
                 aug_trans: float = 1.0,
                 aug_heavy_p: float = 0.0, aug_heavy_scale: float = 3.0,
                 labeled: bool = True, preload: bool = True):
        self.cases = list(cases)
        self.root = Path(root)
        self.aug = aug
        self.aug_affine = aug_affine
        self.aug_elastic = aug_elastic
        self.aug_trans = aug_trans
        self.aug_heavy_p = aug_heavy_p
        self.aug_heavy_scale = aug_heavy_scale
        self.labeled = labeled
        self._cache = {}
        if preload:                    # 全部装进内存：24 例约 400MB，省掉每轮磁盘 IO
            for c in self.cases:
                self._cache[c] = self._load(c)

    def __len__(self):
        return len(self.cases)

    def _load(self, case):
        ct = np.load(self.root / f"{case}_ct.npy").astype(np.float32)
        mr = np.load(self.root / f"{case}_mr.npy").astype(np.float32)
        ctl = np.load(self.root / f"{case}_ctlab.npy").astype(np.int64)
        mrl = np.load(self.root / f"{case}_mrlab.npy").astype(np.int64)
        return ct, mr, ctl, mrl

    def __getitem__(self, i):
        case = self.cases[i]
        ct, mr, ctl, mrl = self._cache.get(case) or self._load(case)

        t = lambda a: torch.from_numpy(a).unsqueeze(0)      # noqa: E731  (1,D,H,W)
        ct_t, mr_t = t(ct), t(mr)
        ctl_t, mrl_t = t(ctl), t(mrl)

        if self.aug:
            # ⚠️ 每样本随机增广强度，且**包含接近 0 的简单样本**。
            # 若固定用强形变，网络会把「大形变」当常态，遇到真实的小残差时
            # 反而过度纠正（实测：验证分数从 0.6417 掉到 0.6342）。
            s = float(torch.rand(1).item())
            # 「低概率强错位」档：018 的真实残差是 ~13 体素（52mm）的 z 平移，
            # 而常规增广的平移 σ 只有 ~6·s 体素（s~U[0,1]）—— 即 13 体素在 2σ 以外，
            # 网络基本没见过这么大的全局错位，折外自然纠正不了（全量模型见过它 → 0.836）。
            # ⇒ 以概率 p 把强度抬到 aug_heavy_scale 倍，专门补上这个尾巴。
            # ⚠️ 默认 p=0.0：短路、不消耗随机数 ⇒ 行为与改动前逐位一致。
            if self.aug_heavy_p > 0.0 and float(torch.rand(1).item()) < self.aug_heavy_p:
                s = self.aug_heavy_scale * float(torch.rand(1).item())
            flow = random_flow(ct.shape, self.aug_affine * s, self.aug_elastic * s,
                               trans_scale=self.aug_trans)
            mr_t = warp(mr_t.unsqueeze(0), flow.unsqueeze(0), "bilinear")[0]
            mrl_oh = one_hot(mrl_t.unsqueeze(0)).squeeze(0)
            mrl_t = warp(mrl_oh.unsqueeze(0), flow.unsqueeze(0),
                         "bilinear")[0].argmax(0, keepdim=True)

        x = torch.cat([ct_t, mr_t], dim=0)                  # (2,D,H,W)
        return {"x": x, "ct_lab": ctl_t, "mr_lab": mrl_t,
                "case": case}


def random_flow(size, aff_scale: float = 1.0, el_scale: float = 1.0,
                elastic_cp: int = 4, elastic_mag: float = 3.0,
                trans_scale: float = 1.0):
    """
    生成随机形变位移场（体素单位），用于增广：mr_aug(p) = mr(p + flow(p))。

    aff_scale / el_scale 为 0 时对应分量关闭。
    """
    D, H, W = size
    flow = torch.zeros(3, D, H, W, dtype=torch.float32)

    if aff_scale > 0:
        ang = torch.randn(3) * (np.deg2rad(8.0) * aff_scale)
        sc = 1.0 + torch.randn(3) * (0.06 * aff_scale)
        tr = torch.randn(3) * (6.0 * aff_scale * trans_scale)
        cx, cy, cz = torch.randn(3) * (np.deg2rad(5.0) * aff_scale)

        cos, sin = torch.cos(ang), torch.sin(ang)
        Rx = torch.tensor([[1, 0, 0], [0, cos[0], -sin[0]], [0, sin[0], cos[0]]])
        Ry = torch.tensor([[cos[1], 0, sin[1]], [0, 1, 0], [-sin[1], 0, cos[1]]])
        Rz = torch.tensor([[cos[2], -sin[2], 0], [sin[2], cos[2], 0], [0, 0, 1]])
        A = Rz @ Ry @ Rx @ torch.diag(sc)

        z, y, x = torch.meshgrid(
            torch.arange(D, dtype=torch.float32),
            torch.arange(H, dtype=torch.float32),
            torch.arange(W, dtype=torch.float32), indexing="ij")
        # (3,D,H,W)，体素坐标轴顺序 (x, y, z)
        P = torch.stack([x, y, z], 0)
        C = torch.tensor([(W - 1) / 2, (H - 1) / 2, (D - 1) / 2]).view(3, 1, 1, 1)

        # 绕质心旋转缩放 + 平移（再用一条小幅剪切，模拟仿射残差）
        sh = torch.randn(3) * (0.04 * aff_scale)
        S = torch.eye(3) + torch.tensor([[0, sh[0], sh[2]], [sh[0], 0, sh[1]],
                                         [sh[2], sh[1], 0]])
        M = A @ S
        # (3,3) @ (3,D,H,W)：用 einsum 避免广播歧义
        Pc = torch.einsum("ij,jdhw->idhw", M, P - C) + C + tr.view(3, 1, 1, 1)
        # 采样坐标相对原坐标的位移 = Pc - P
        flow = flow + (Pc - P)

    if el_scale > 0:
        low = torch.randn(1, 3, elastic_cp, elastic_cp, elastic_cp) * elastic_mag * el_scale
        f = F.interpolate(low, size=(D, H, W), mode="trilinear",
                          align_corners=True)[0]
        # 高强度区（身体）之外衰减，避免背景乱动
        flow = flow + f

    return flow


def load_geom(root: Path) -> dict:
    with open(Path(root) / "_geom.json", encoding="utf-8") as f:
        return json.load(f)
