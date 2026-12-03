# 跨模态腹部 CT-MR 形变配准与智能形变场预测

> 省赛参赛作品 · 腹部 CT 与 MR 跨模态形变配准
> 平台评测 DSC **0.9247**，DSC30 **0.9106**

---

## 一、赛题与任务

给定同一患者腹部的 **CT** 与 **MR** 图像，输出作用在 **原始 CT 网格** 上的三通道形变场，使 MR 对齐到 CT。

官方对提交结果的硬约束：

- 形变场为三通道、单位 **毫米**、`float32`；
- 几何（尺寸 / 间距 / 原点 / 方向）必须与原始 `ct.nii` **完全一致**；
- 初始错位最大可达约 2 米，算法必须能解；
- 评分按器官级 Dice（肝、脾、肾）计算，另统计形变后 Dice 低于 0.3 的体素比例（DSC30）。

## 二、方法概览

整体是**两级配准**：

1. **全局对齐**：基于器官质心与刚性配准，消除大尺度平移/旋转（可处理接近 2 米的初始错位）；
2. **形变精修**：3D U-Net 预测稠密位移场。网络与 VoxelMorph 同源（编码器通道一致），**训练、推理、导出、精修代码均为本项目自行实现**；
3. **推理端精修**：MIND + 平滑、6-DOF 刚体（器官概率 soft-Dice 驱动）、多尺度稠密与器官加权；最后用多个种子的全量模型做等权集成。

> 说明：`refine_rebuilt/` 是对比赛期间推理端精修代码的**重建版**（原件随母库清理丢失），重建依据见该目录下 `README_重建说明.md`。

## 三、评测结果

| 指标 | 结果 |
|---|---|
| DSC（全器官平均） | **0.9247** |
| DSC30（形变后 Dice 最低 30% 体素） | **0.9106** |

（数据为赛事平台评测结果；本地折外分数仅作代理指标，两者口径不同。）

## 四、目录结构

```
.
├── common/            公共工具：病例 ID、全局变换、预处理标识
├── data/              数据检查、标签归一、辅助分析、预处理构建
├── models/            全局对齐、网络训练与推理、开源模型适配
├── refine_rebuilt/    推理端精修（重建版）与多模型集成
├── eval/              DSC / DSC30 评估、几何校验、难例诊断
├── submit/            官方提交包构建与校验
├── baselines/         刚性与 B 样条基线
├── tests/             导出边界与回归测试
├── third_party/       第三方参考实现源码（不含数据与权重）
├── requirements.txt   Python 依赖
└── run_testset.sh     官方测试集推理入口
```

## 五、环境

- Python **3.11**（不要用 3.14，SimpleITK / MONAI 支持不完整）
- CUDA 12.6 对应 PyTorch（本项目使用 `torch==2.9.1`，RTX 4060）
- 其余依赖见 `requirements.txt`

安装注意（Windows 实测坑）：

```bash
conda create -n xmodal python=3.11 -y
conda activate xmodal
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
# torch 必须单独从官方源装，PyPI/清华镜像给的是 CPU 版
pip install torch==2.9.1 torchvision --index-url https://download.pytorch.org/whl/cu126
```

## 六、运行流程

> `run_testset.sh` 按比赛工作区结构编写（原路径含 `02_code/`、`06_tmp/`），
> 在本仓库中已把代码路径调整为根目录；模型权重与数据不随仓库提供，运行前需自行准备。

1. 数据准备与检查：`data/build_processed.py`、`data/check_integrity.py`
2. 全局对齐：`models/prepare_aligned.py`、`models/recover_global_tx.py`
3. 训练：`models/vm_train_os.py`（多折、多种子）
4. 推理：`models/vm_infer_os.py`
5. 集成与精修：`refine_rebuilt/ensemble_fields.py`、`refine_rebuilt/run_refine.py`
6. 打包提交：`submit/make_submission.py`（校验几何、单位、位移上限）

官方测试集一条命令入口：

```bash
bash run_testset.sh <测试集根目录> <输出目录>
```

## 七、数据与权重

- 比赛数据由主办方提供，**不在本仓库中**，也不得转用于其它用途；
- 训练权重（`best.pt`）、中间形变场、提交包均未包含；
- `third_party/` 仅保留第三方源码，已剔除其示例数据与权重。

## 八、第三方组件

| 组件 | 用途 | 许可证 |
|---|---|---|
| [voxelmorph](https://github.com/voxelmorph/voxelmorph) | 形变网络结构参考 | Apache-2.0 |
| [LapIRN](https://github.com/cwmok/LapIRN) | 多尺度配准参考实现 | MIT |

本项目代码与第三方代码的边界见各目录说明；第三方代码遵循其原始许可证。

## 九、说明

- 本仓库用于作品展示与学习交流；
- 比赛数据、标签、权重不公开，复现需自行向主办方申请数据；
- 详细技术路线与实验记录见各目录说明与 `refine_rebuilt/README_重建说明.md`。
