# -*- coding: utf-8 -*-
"""
【重建版】推理端精修总入口。

⚠️ 原件 `run_refine.py` 未随存档保留，本文件按 03_过程文档 记载的链路重建：
   初始流(可选) → [实例优化 IPO] → [6-DOF 刚体] → [多尺度稠密] → [尾部 MIND] → 导出

参数名对齐文档（35/45/46/49 各篇）：
   --dense-scales 6,12,24,48   --dense-iters   --dense-cap 8
   --dense-lam-img 0.5         --dense-img-organ
   --tail-mind-steps 200       --tail-mind-organ
   --organ-rigid               --rigid-max-deg 3

示例（需要数据；本机已无数据，故未实跑）：
   python refine_rebuilt/run_refine.py \
       --analysis <分析网格缓存> --aligned <对齐目录> \
       --fields <集成场目录: 06_tmp 里 ensemble 的输出> \
       --ct-prob <CT 器官概率目录> --mr-prob <MR 器官概率目录> \
       --cases pair_025,pair_026 --out <输出场目录> \
       --dense-scales 6,12,24,48 --dense-cap 8 --dense-img-organ \
       --tail-mind-steps 200 --tail-mind-organ

所有环节默认**关闭**（旧行为=直接透传初始流），保证可做单变量对照。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

_HERE = Path(__file__).resolve().parent
_CODE = _HERE.parent
for p in (str(_CODE), str(_HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from models.vm_infer import export_from_flow          # noqa: E402
from models.vm_lib import load_geom                   # noqa: E402
import local_refine as LR                             # noqa: E402

FIELD_EXTS = (".nii.gz", ".nii")


# ==========================================================================
# 初始场：CT 网格物理 mm → 分析网格体素位移
# ==========================================================================
def _find_field(d: Path, case: str) -> Path | None:
    bare = case[len("pair_"):] if case.startswith("pair_") else case
    for c in (case, bare):
        for ext in FIELD_EXTS:
            f = d / f"{c}{ext}"
            if f.exists():
                return f
    return None


def load_init_flow(fields: Path | None, case: str, geom: dict,
                   size_xyz) -> np.ndarray:
    """返回 (D,H,W,3) 分析网格体素位移；无初始场时返回零流。"""
    size = tuple(size_xyz)
    if fields is None:
        return np.zeros(size + (3,), dtype=np.float32)
    f = _find_field(Path(fields), case)
    if f is None:
        print(f"  {case}: 初始场目录里没有该例 → 零流起步", flush=True)
        return np.zeros(size + (3,), dtype=np.float32)

    img = sitk.ReadImage(str(f))
    ref = sitk.Image(geom["size"], sitk.sitkVectorFloat32)
    ref.SetOrigin(tuple(geom["origin"]))
    ref.SetSpacing(tuple(geom["spacing"]))
    ref.SetDirection(tuple(geom["direction"]))
    rf = sitk.ResampleImageFilter()
    rf.SetReferenceImage(ref)
    rf.SetInterpolator(sitk.sitkLinear)
    rf.SetDefaultPixelValue(0.0)
    rf.SetOutputPixelType(sitk.sitkVectorFloat32)
    res = rf.Execute(img)
    mm = sitk.GetArrayFromImage(res).astype(np.float32)      # (D,H,W,3) 单位 mm
    sp = float(geom["spacing"][0])
    return mm / sp                                           # → 体素


# ==========================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="推理端精修（重建版）")
    ap.add_argument("--analysis", required=True, help="分析网格缓存（含 _geom.json）")
    ap.add_argument("--aligned", required=True, help="对齐目录（ct/ mr/ global_tx/）")
    ap.add_argument("--fields", default=None, help="初始场目录（CT 网格 mm）；省略=零流")
    ap.add_argument("--ct-prob", default=None, help="CT 器官概率目录 *.npy")
    ap.add_argument("--mr-prob", default=None, help="MR 器官概率目录 *.npy")
    ap.add_argument("--cases", required=True, help="逗号分隔，可写 pair_025 或 025")
    ap.add_argument("--out", required=True)

    ap.add_argument("--ipo-steps", type=int, default=0, help="实例优化步数（0=关）")
    ap.add_argument("--ipo-lr", type=float, default=0.05)
    ap.add_argument("--ipo-cap", type=float, default=2.0, help="IPO 残差上限（体素）")

    ap.add_argument("--organ-rigid", action="store_true", help="启用 6-DOF 刚体精修")
    ap.add_argument("--rigid-max-deg", type=float, default=3.0)
    ap.add_argument("--rigid-max-vox", type=float, default=2.0)
    ap.add_argument("--rigid-steps", type=int, default=120)

    ap.add_argument("--dense-scales", default="", help="如 6,12,24,48（空=关）")
    ap.add_argument("--dense-iters", type=int, default=150)
    ap.add_argument("--dense-cap", type=float, default=8.0)
    ap.add_argument("--dense-lr", type=float, default=0.05)
    ap.add_argument("--dense-lam-img", type=float, default=1.0,
                    help="器官区外图像项权重（<1 即器官加权；文档 λ0.5）")
    ap.add_argument("--dense-img-organ", action="store_true",
                    help="稠密阶段启用器官加权（需 --ct-prob）")
    ap.add_argument("--dense-img-dilate", type=int, default=2,
                    help="器官 mask 膨胀体素数")
    ap.add_argument("--dense-smooth", type=float, default=0.0)

    ap.add_argument("--tail-mind-steps", type=int, default=0,
                    help="尾部 MIND 步数（文档 200）")
    ap.add_argument("--tail-mind-organ", action="store_true")
    ap.add_argument("--tail-mind-cap", type=float, default=1.0)

    ap.add_argument("--export-method", default="auto",
                    choices=["auto", "global_tx", "rigid"])
    ap.add_argument("--gpu", default="cuda")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    device = args.gpu if (args.gpu == "cpu" or torch.cuda.is_available()) else "cpu"
    geoms = load_geom(Path(args.analysis))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = [c.strip() if c.strip().startswith("pair_") else f"pair_{c.strip()}"
             for c in args.cases.split(",") if c.strip()]
    scales = tuple(int(s) for s in args.dense_scales.replace(" ", "").split(",") if s)

    for case in cases:
        print(f"=== {case} ===", flush=True)
        if case not in geoms:
            print(f"  ❌ 分析缓存里没有 {case}，跳过", flush=True)
            continue
        geom = geoms[case]
        size = tuple(int(v) for v in geom["size"])

        ct_np, mr_np, _ = LR.load_case(Path(args.analysis), case)
        ct = LR.to_tensor(ct_np, device)
        mr = LR.to_tensor(mr_np, device)

        flow_np = load_init_flow(Path(args.fields) if args.fields else None,
                                 case, geom, size)
        flow = LR.flow_to_tensor(flow_np, device)

        prob = None
        if args.ct_prob:
            pf = Path(args.ct_prob) / f"{case}_prob.npy"
            if pf.exists():
                prob = LR.load_prob(pf)
            else:
                print(f"  ⚠️ 缺 CT 概率 {pf.name}，器官相关功能退化为全图", flush=True)

        mr_prob = None
        if args.mr_prob:
            mf = Path(args.mr_prob) / f"{case}_prob.npy"
            if mf.exists():
                mr_prob = torch.from_numpy(LR.load_prob(mf))[None].to(device)

        # ---- 1) 实例优化 ----
        if args.ipo_steps > 0:
            flow, _ = LR.instance_optimize(ct, mr, flow, steps=args.ipo_steps,
                                           lr=args.ipo_lr, cap_vox=args.ipo_cap,
                                           verbose=args.verbose)

        # ---- 2) 6-DOF 刚体（需双模态概率）----
        if args.organ_rigid:
            if prob is None or mr_prob is None:
                print("  ⚠️ 缺器官概率，跳过刚体精修", flush=True)
            else:
                ctp = torch.from_numpy(prob)[None].to(device)
                flow, ang, tv = LR.rigid_6dof(
                    flow, ctp, mr_prob, max_deg=args.rigid_max_deg,
                    max_vox=args.rigid_max_vox, steps=args.rigid_steps,
                    verbose=args.verbose)
                print(f"  刚体：{ang:.2f}° / {tv.round(2)} vox", flush=True)

        # ---- 3) 多尺度稠密 ----
        if scales:
            w = None
            if args.dense_img_organ and prob is not None:
                w = LR.organ_weight_map(prob, dilate_vox=args.dense_img_dilate,
                                        lam=args.dense_lam_img, device=device)
            flow = LR.dense_multiscale(ct, mr, flow, scales=scales,
                                       iters=args.dense_iters, cap_vox=args.dense_cap,
                                       lr=args.dense_lr, weight=w,
                                       smooth_w=args.dense_smooth,
                                       verbose=args.verbose)

        # ---- 4) 尾部 MIND ----
        if args.tail_mind_steps > 0:
            w = None
            if args.tail_mind_organ and prob is not None:
                w = LR.organ_weight_map(prob, dilate_vox=2,
                                        lam=args.dense_lam_img, device=device)
            flow, _ = LR.tail_mind(ct, mr, flow, steps=args.tail_mind_steps,
                                   cap_vox=args.tail_mind_cap, weight=w,
                                   verbose=args.verbose)

        # ---- 5) 导出到 CT 网格（复用生产函数）----
        flow_dhw3 = LR.flow_to_numpy(flow)
        gt = Path(args.aligned) / "global_tx"
        info = export_from_flow(case, flow_dhw3, geom, Path(args.aligned), out,
                                global_tx=gt if gt.exists() else None,
                                method=args.export_method)
        print(f"  导出：{info}", flush=True)

    print(f"✅ 完成：{out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
