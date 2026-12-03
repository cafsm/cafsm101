# -*- coding: utf-8 -*-
"""
用训练好的形变网络生成提交用的形变场（CT 网格，物理 mm）。

链路
----
    分析网格(128³@3mm) 预测位移(体素)
      → 换 mm → 重采样回 CT 网格  =  阶段 2 的形变场 tx_dl
      → 与阶段 1 的刚性场复合  T(p) = tx_rigid(tx_dl(p))
      → 导出（与 code/README.md 第 4 节口径一致）

TTA（可选）：沿三个轴各做一次翻转 + 预测 + 翻回再平均，推理端免费涨点。

用法
----
    python 02_code/models/vm_infer.py \
        --ckpt 06_tmp/vm_v1/best.pt --analysis 01_data/analysis \
        --aligned 01_data/aligned --cases 017,...,024 \
        --out 06_tmp/vm_v1_fields [--tta]

    # 自检：确认自建的 mm 位移场与代码库约定一致（零场 → 纯刚性结果）
    python 02_code/models/vm_infer.py --selfcheck
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.vm_lib import UNet3D, warp  # noqa: E402

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

SPACING = 3.0


def flow_np_to_sitk(flow_vox: np.ndarray, geom: dict) -> sitk.Image:
    """
    flow_vox: (D,H,W,3)，通道顺序 (x,y,z)，单位=体素（沿网格轴）。
    返回分析网格上的物理 mm 矢量图（几何取自 geom）。

    🔴 2026-10-11 修正：体素位移 → 物理位移必须**两步**
        u_phys = direction @ (spacing ⊙ u_voxel)

    旧实现只做了 `flow * spacing`，**漏掉 direction**。对单位方向（009–024，
    也是 017–024 折外验证的病例）无影响；但对 001–008 的 diag(-1,-1,1) 等
    非单位方向会导错方向。判定实验见 02_code/eval/check_field_geometry.py
    （H1 判定，19/19 PASS：SimpleITK 按物理轴解释矢量场）。
    """
    sp = np.asarray(geom["spacing"], dtype=np.float64)
    D = np.asarray(geom["direction"], dtype=np.float64).reshape(3, 3)
    u = flow_vox.astype(np.float64) * sp.reshape(1, 1, 1, 3)        # spacing ⊙ u_voxel
    u_phys = np.einsum("ij,zyxj->zyxi", D, u).astype(np.float32)    # direction @ ...
    img = sitk.GetImageFromArray(u_phys, isVector=True)
    img.SetSpacing([float(v) for v in geom["spacing"]])
    img.SetOrigin([float(v) for v in geom["origin"]])
    img.SetDirection([float(v) for v in geom["direction"]])
    return img


@torch.no_grad()
def predict_flow(model, x: torch.Tensor, tta: bool = False,
                 iters: int = 1) -> torch.Tensor:
    """
    x: (1,2,D,H,W) → flow (1,3,D,H,W) 体素单位。

    iters>1 时做**迭代精配准**：把预测出的位移场实际应用到浮动图上，
    再让网络在新图上预测一次，最后用位移场复合公式叠加：

        φ_total(p) = φ_new(p) + φ_old(p + φ_new(p))     即 φ_new + warp(φ_old, φ_new)

    动机：018 这类**全局对齐本身就很差**的病例，单次预测能表达的错位有限；
    迭代可以逐步把大错位吃掉。纯推理端技巧，不需要重训。
    """
    if iters <= 1:
        return _predict_once(model, x, tta)

    ct, cur = x[:, 0:1], x[:, 1:2]
    total = None
    for i in range(iters):
        f = _predict_once(model, torch.cat([ct, cur], dim=1), tta)
        total = f if i == 0 else f + warp(total, f)
        cur = warp(cur, f)
    return total


@torch.no_grad()
def _predict_once(model, x: torch.Tensor, tta: bool = False) -> torch.Tensor:
    """x: (1,2,D,H,W) → flow (1,3,D,H,W) 体素单位。"""
    if not tta:
        return model(x)

    flows = []
    for dim in (2, 3, 4):
        for flip in (False, True):
            xx = torch.flip(x, [dim]) if flip else x
            f = model(xx)
            if flip:
                f = torch.flip(f, [dim])
                # 通道顺序是 (x,y,z)，对应张量空间轴 (W,H,D) = dims (4,3,2)
                # ⇒ 张量 dim 上的位移分量索引是 4-dim（翻转轴的分量必须取反）
                f[:, 4 - dim] = -f[:, 4 - dim]
            flows.append(f)
    return torch.stack(flows, 0).mean(0)


def load_global_affine(global_tx: Path, case: str) -> tuple[np.ndarray, np.ndarray] | None:
    """
    读 `{global_tx}/{case}.json` 里的解析全局变换 (M, b)：q = M @ p + b（物理 mm）。

    找不到返回 None（调用方回退到旧的有限场复合，并显式告警）。
    """
    from common.global_tx import load_global_tx
    return load_global_tx(global_tx, case)


def compose_analytic(ct_img: sitk.Image, dl_ct: sitk.Image,
                     M: np.ndarray, b: np.ndarray,
                     chunk: int = 16) -> sitk.Image:
    """
    D(p) = T_global(p + u_local(p)) - p，**解析**复合，全域可算。

    为什么不能再走「先把全局变换栅格化成 rigid_field 再复合」：
    DisplacementFieldTransform 在定义域外退回恒等映射，一旦局部位移把点推出
    CT 网格，全局平移/旋转整项丢失（2026-10-21 审查：025 某体素全局项约
    (-6, 156, -1139) mm，提交场却只有 (1.2, -2.0, 5.1) mm）。

    展开：D = (M-I)p + M·u + b —— 全部是逐体素的线性运算，按 z 分块避免
    512×512×142 的三分量 float64 一次吃掉近 1 GB。
    """
    size = ct_img.GetSize()
    sp = np.asarray(ct_img.GetSpacing(), dtype=np.float64)
    org = np.asarray(ct_img.GetOrigin(), dtype=np.float64)
    D = np.asarray(ct_img.GetDirection(), dtype=np.float64).reshape(3, 3)

    dl_view = sitk.GetArrayViewFromImage(dl_ct)          # (z,y,x,3) 不拷贝
    if tuple(dl_view.shape[:3]) != (size[2], size[1], size[0]) or dl_view.shape[3] != 3:
        raise ValueError(f"局部位移场几何 {dl_view.shape} 与 CT {size} 不符")

    out = np.empty(dl_view.shape, dtype=np.float32)
    A = M - np.eye(3)
    i = np.arange(size[0], dtype=np.float64) * sp[0]
    j = np.arange(size[1], dtype=np.float64) * sp[1]
    kk = np.arange(size[2], dtype=np.float64) * sp[2]

    for z0 in range(0, size[2], chunk):
        z1 = min(z0 + chunk, size[2])
        K, J, I = np.meshgrid(kk[z0:z1], j, i, indexing="ij")
        vox = np.stack([I, J, K], axis=-1)               # spacing ⊙ 索引
        p = org + vox @ D.T                              # 体素中心物理坐标
        u = dl_view[z0:z1].astype(np.float64)
        out[z0:z1] = (p @ A.T + u @ M.T + b).astype(np.float32)

    field = sitk.GetImageFromArray(out, isVector=True)
    field.CopyInformation(ct_img)
    return field


def compose_via_rigid_field(ct_img: sitk.Image, dl_ct: sitk.Image,
                            rigid: sitk.Image) -> sitk.Image:
    """
    旧实现（保留用于 A/B 对照）：把全局变换栅格化成有限场后复合。
    ⚠️ 定义域外会丢全局项 —— 只应在复现旧结果/逐例对照时使用。
    """
    comp = sitk.CompositeTransform(3)
    # ⚠️ DisplacementFieldTransform 只吃 VectorFloat64（float32 会直接抛错）
    # 作用顺序：后加的先作用（check_field_geometry.py 已实测判定）
    # ⇒ T(p) = rigid(dl(p))
    comp.AddTransform(sitk.DisplacementFieldTransform(
        sitk.Cast(rigid, sitk.sitkVectorFloat64)))          # 后作用
    comp.AddTransform(sitk.DisplacementFieldTransform(
        sitk.Cast(dl_ct, sitk.sitkVectorFloat64)))          # 先作用
    return sitk.TransformToDisplacementField(
        comp, sitk.sitkVectorFloat32, ct_img.GetSize(), ct_img.GetOrigin(),
        ct_img.GetSpacing(), ct_img.GetDirection())


def export_from_flow(case: str, flow: np.ndarray, geom: dict,
                     aligned: Path, out: Path,
                     global_tx: Path | None = None,
                     method: str = "auto") -> str:
    """
    把**分析网格上的体素位移**（(D,H,W,3)，本项目 (x,y,z) 分量序）导出成
    CT 网格上的物理 mm 形变场，并与阶段 1 全局变换复合。

    这是推理链的公共末端；`run_case` 与开源基线推理共用它。

    method
    ------
    auto      有 `{aligned}/global_tx/{case}.json` 就用解析复合；
              没有则退回旧有限场复合并告警（默认）。
    global_tx 强制解析复合，缺变换文件直接报错。
    rigid     **强制旧实现**，只用于新旧导出逐例对照。
    """
    dl_field = flow_np_to_sitk(flow, geom)

    # 重采样到 CT 网格（位移单位 mm，且两网格方向一致 → 逐分量插值即可）
    ct_img = sitk.ReadImage(str(aligned / "ct" / f"{case}.nii.gz"))
    rf = sitk.ResampleImageFilter()
    rf.SetReferenceImage(ct_img)
    rf.SetInterpolator(sitk.sitkLinear)
    rf.SetDefaultPixelValue(0.0)
    rf.SetOutputPixelType(sitk.sitkVectorFloat32)
    dl_ct = rf.Execute(dl_field)

    if method not in ("auto", "global_tx", "rigid"):
        raise ValueError(f"未知导出方式: {method}")

    gt = None
    if method != "rigid":
        gt_dir = Path(global_tx) if global_tx is not None else aligned / "global_tx"
        gt = load_global_affine(gt_dir, case)

    if gt is not None:
        field = compose_analytic(ct_img, dl_ct, gt[0], gt[1])
    elif method == "global_tx":
        raise FileNotFoundError(
            f"{case}: 要求解析全局变换但找不到 {(global_tx or aligned / 'global_tx') / (case + '.json')}")
    else:
        if method == "auto":
            print(f"  [!] {case} 没有解析全局变换，退回有限 rigid_field 复合"
                  f"（边界仍会丢全局项）", flush=True)
        rigid = sitk.ReadImage(str(aligned / "rigid_field" / f"{case}.nii.gz"))
        field = compose_via_rigid_field(ct_img, dl_ct, rigid)

    out.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(field, str(out / f"{case}.nii.gz"))
    return case


def run_case(case: str, model, analysis: Path, aligned: Path, out: Path,
             tta: bool, device: str, iters: int = 1,
             global_tx: Path | None = None, method: str = "auto") -> str:
    geom_all = json.load(open(analysis / "_geom.json", encoding="utf-8"))
    geom = geom_all[case]

    ct = np.load(analysis / f"{case}_ct.npy").astype(np.float32)
    mr = np.load(analysis / f"{case}_mr.npy").astype(np.float32)

    if model is None:                       # --zeroflow：验证链路用
        sz = [int(v) for v in geom["size"]]
        flow = np.zeros((sz[2], sz[1], sz[0], 3), dtype=np.float32)
    else:
        x = torch.from_numpy(np.stack([ct, mr], 0)).unsqueeze(0).to(device)
        flow = predict_flow(model, x, tta, iters)[0].cpu().numpy().transpose(1, 2, 3, 0)

    return export_from_flow(case, flow, geom, aligned, out,
                            global_tx=global_tx, method=method)


def _zero_field_like(ref: sitk.Image) -> sitk.Image:
    """构造与 ref 同几何的零位移矢量场（注意 SimpleITK 矢量图不支持 `* 0`）。"""
    arr = np.zeros((3,) + tuple(ref.GetSize()[::-1]), dtype=np.float32)
    img = sitk.GetImageFromArray(arr.transpose(1, 2, 3, 0), isVector=True)
    img.CopyInformation(ref)
    return sitk.Cast(img, sitk.sitkVectorFloat32)


def selfcheck(aligned: Path) -> int:
    """
    自检：确认「零位移 = 不动」，且位移场的**方向与单位**符合契约。

    真正的端到端验证请用 `--zeroflow`（零位移走完整条推理链，应逐例复现
    纯刚性分数 0.6352 / 0.4648）。本函数是更底层的单元级检查。
    """
    case = "pair_017"
    ct_img = sitk.ReadImage(str(aligned / "ct" / f"{case}.nii.gz"))
    rigid = sitk.ReadImage(str(aligned / "rigid_field" / f"{case}.nii.gz"))
    mr_lab = sitk.ReadImage(str(aligned / "mr_label" / f"{case}.nii.gz"))

    def warp_lab(field):
        r = sitk.ResampleImageFilter()
        r.SetReferenceImage(ct_img)
        r.SetTransform(sitk.DisplacementFieldTransform(
            sitk.Cast(field, sitk.sitkVectorFloat64)))
        r.SetInterpolator(sitk.sitkNearestNeighbor)
        r.SetDefaultPixelValue(0)
        return sitk.GetArrayFromImage(r.Execute(mr_lab))

    ok = True

    # (1) 零位移应当「原地不动」：与原始 MR 标签（已是 CT 网格）逐位相同
    zero = _zero_field_like(rigid)
    w_zero = warp_lab(zero)
    same = np.array_equal(w_zero, sitk.GetArrayFromImage(mr_lab))
    print(f"[自检1] 零位移 warp == 原图标签: {same}（应为 True）")
    ok &= bool(same)

    # (2) 单位自检：沿 x 平移 n 体素，标签应整体沿 -x 移动 n 体素
    n, sp = 5, rigid.GetSpacing()
    arr = np.zeros((3,) + tuple(rigid.GetSize()[::-1]), dtype=np.float32)
    arr[0, :, :, :-n] = n * sp[0]                 # x 方向 +n 体素的 mm 位移
    shift = sitk.GetImageFromArray(arr.transpose(1, 2, 3, 0), isVector=True)
    shift.CopyInformation(rigid)
    w = warp_lab(sitk.Cast(shift, sitk.sitkVectorFloat32))
    rolled = np.roll(sitk.GetArrayFromImage(mr_lab), -n, axis=2)
    agree = float((w == rolled).mean())
    print(f"[自检2] 沿 x 平移 {n} 体素后与 np.roll 一致率: {agree:.4f}（应≈1.0）")
    ok &= agree > 0.99

    print(f"[自检] 标签体素 肝={int((w_zero == 1).sum())} 脾={int((w_zero == 2).sum())} "
          f"肾={int((w_zero == 3).sum())}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--analysis")
    ap.add_argument("--aligned")
    ap.add_argument("--cases", default="017,018,019,020,021,022,023,024")
    ap.add_argument("--out")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--iters", type=int, default=1,
                    help="迭代精配准次数；>1 时把预测场应用后再预测（治大错位病例）")
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--zeroflow", action="store_true",
                    help="不用模型，输出零位移（应复现纯刚性分数）——链路验证")
    ap.add_argument("--global-tx", default=None,
                    help="解析全局变换目录（默认 <aligned>/global_tx）")
    ap.add_argument("--export-method", default="auto",
                    choices=["auto", "global_tx", "rigid"],
                    help="导出复合方式：global_tx=解析复合（修复版），"
                         "rigid=旧有限场复合（仅对照）")
    ap.add_argument("--gpu", default="cuda")
    args = ap.parse_args()

    if args.selfcheck:
        return selfcheck(Path(args.aligned))

    device = args.gpu if torch.cuda.is_available() else "cpu"
    if args.zeroflow:
        model = None
        print("零位移模式（链路自检）")
    else:
        ck = torch.load(args.ckpt, map_location=device, weights_only=False)
        model = UNet3D(int_steps=ck["args"].get("int_steps", 0)).to(device)
        model.load_state_dict(ck["model"])
        model.eval()
        print(f"载入 {args.ckpt}（最佳 ep{ck['best']['epoch']}，"
              f"验证 mean {ck['best']['mean']:.4f}）TTA={args.tta}")

    from common.caseid import norm_pair_case
    cases = [norm_pair_case(c) for c in args.cases.split(",") if c.strip()]
    out = Path(args.out)
    for c in cases:
        run_case(c, model, Path(args.analysis), Path(args.aligned), out,
                 args.tta, device, args.iters,
                 global_tx=Path(args.global_tx) if args.global_tx else None,
                 method=args.export_method)
        print(f"  {c} → {out / (c + '.nii.gz')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
