# 第三方源码来源档案（VoxelMorph）

## 来源

| 项 | 值 |
|---|---|
| 项目 | voxelmorph/voxelmorph（官方） |
| 仓库 | https://github.com/voxelmorph/voxelmorph |
| **tag** | **v0.2** |
| **commit** | **a9204a0e2be6fc9d870c4cbfbd1198419d950806** |
| 许可证 | **Apache-2.0**（见同目录 `LICENSE.md`） |
| 拉取日期 | 2026-10-11（北京时间） |
| 拉取方式 | `https://codeload.github.com/voxelmorph/voxelmorph/tar.gz/<commit>` |
| 原始压缩包 | `02_code/third_party/_download/voxelmorph_v0.2_a9204a0e....tar.gz` |

## 为什么固定 tag v0.2（而不是 dev / v0.3）

- dev 分支（含 **v0.3**）已重构为 `voxelmorph/nn/` 布局，**强依赖第三方包
  `neurite`**，并且 `nn/losses.py` 里的 `NCC`/`MSE` 等已标记弃用、调用即
  `NotImplementedError`。
- **tag v0.2** 是论文（Balakrishnan et al., *VoxelMorph*, 2019）所述的、
  **自包含的纯 PyTorch 实现**（`voxelmorph/torch/{layers,losses,networks,modelio,utils}.py`），
  只需 `torch` + `numpy`，无需 `neurite` / `skimage` / `pystrum`，最省依赖、最可复现。

## 本地必要修改

**官方源码文件保持与 pinned commit 逐字节一致，未做任何改动。**

为使其在当前环境（Python 3.11 + torch 2.9.1）可用，由**本项目自己的**
`02_code/models/open_source_adapter.py` 在运行时打两个**等价兼容补丁**，
不改动本目录任何文件：

1. **最小包桩**：官方 `voxelmorph/__init__.py` 会 `import neurite` 并
   `from .py.utils import default_unet_features`（后者依赖 skimage / pystrum）。
   适配层注册一个 `voxelmorph` 包桩，只补 `default_unet_features`
   （函数体照抄官方 `voxelmorph/py/utils.py:15-20`），使
   `voxelmorph/torch/*` 三个纯 torch 文件可被**原样导入**。
2. **`inspect.getargspec` 回填**：官方 `torch/modelio.py:14` 用了该函数，
   它在 Python 3.11 已被移除。适配层用 `getfullargspec` 做等价回填。

## 分量顺序差异（对接必读）

实测判别（`02_code/eval/check_field_geometry.py` 第 7 节）：

| | flow 分量顺序 | 通道 0 作用于 |
|---|---|---|
| 官方 VoxelMorph | (D, H, W) = (z, y, x) | D 轴 |
| 本项目 | (W, H, D) = (x, y, z) | W 轴 |

二者**恰好相反**。适配层提供 `vxm_flow_to_project(flow)`（等价于
`flow[:, [2,1,0]]`）做换算；换算后两者 warp 结果一致。

## 使用限制

本项目**未使用** VoxelMorph 的任何医学预训练权重；适配层加载的网络一律
**随机初始化**，仅用主办方提供的训练数据训练（符合比赛规则）。
