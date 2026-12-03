# -*- coding: utf-8 -*-
"""
受控对照训练器：同一数据管线 / 划分 / 预算下比较

    B1  开源架构（官方 VoxelMorph VxmDense）+ 声明式相似度 + 平滑
    B2  同 B1，加器官 soft-Dice 监督
    B3  同 B2，加 MIND 跨模态相似度
    C0  本项目自实现（vm_lib.UNet3D），同样本管线重训 —— 用于与开源版对照

设计原则（交接文档 6 / 9 / 10）
-------------------------------
- 训练/验证共用同一 `AlignedPairDataset`（=旧 vm_train.py 的管线），只换架构与损失。
- 损失一律用**本项目已测**的 vm_lib 实现（soft_dice / ncc_loss / mind_loss /
  grad_smooth），与 dsc_eval 的口径同源；Dice 监督的思想来自 VoxelMorph，
  **不声称原创**。
- 架构若为 'os'，用官方 tag v0.2 的 VxmDense（随机初始化，仅用主办方数据训练）。
  官方 flow 分量序为 (D,H,W)，出口处经 `vxm_flow_to_project` 换成本项目 (x,y,z)。
- 验证只在 analysis 网格上算器官 Dice（快）；最终成绩**必须**另导场跑 dsc_eval。

用法
----
    python 02_code/models/vm_train_os.py --analysis 01_data/analysis_imageonly_v1 \
        --train 001,...,020 --val 021,...,024 --arch os --sim ncc \
        --epochs 150 --out 06_tmp/experiments/B1_foldA
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.preproc_id import algo_fingerprint, read_meta  # noqa: E402
from models.vm_lib import (  # noqa: E402
    AlignedPairDataset, MIND, ORGANS, UNet3D, bend_energy, grad_smooth,
    mind_loss, ncc_loss, one_hot, warp,
)

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def norm_case(c):
    from common.caseid import norm_pair_case      # 唯一实现，见 02_code/common/caseid.py
    return norm_pair_case(c)


def _sha256_of(p: Path) -> str | None:
    """预处理缓存指纹（_meta.json），用于把 checkpoint 与缓存版本绑定（审查 §9.5）。"""
    import hashlib
    if not p.exists():
        return None
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()[:16]


def parse_cases(s):
    return [norm_case(c) for c in s.split(",") if c.strip()]


def build_model(arch: str, inshape, int_steps: int, device: str,
                pad_mode: str = "border",
                flow_init_std: float = 0.02, flow_out_scale: float = 20.0,
                seed: int | None = None):
    """
    arch:
      os        官方 VxmDense 原样（flow 头 init std=1e-5，不缩放）
      os_scaled 官方结构 + flow_init_std=0.02 且**每次前向显式 ×flow_out_scale**
                （这才是本项目 flow_scale=20 的正确等价移植）
      os_reinit 旧 B4「重初始化变体」：把缩放折进初始化 std、前向不缩放（消融用）
      ours      vm_lib.UNet3D（自实现）

    pad_mode: 'border'（本项目默认）或 'zeros'（官方默认）——对照实验两边统一。
    seed: 仅在 os_* 分支用于 flow 头重初始化的确定性；**不重置全局 RNG**。
    """
    if arch in ("os", "os_scaled", "os_reinit"):
        from models import open_source_adapter as osa
        from models.open_source_opt import (build_vxmdense_reinit,
                                            build_vxmdense_scaled)
        kw = dict(int_steps=int_steps, pad_mode=pad_mode)
        if arch == "os":
            return osa.build_vxmdense(tuple(inshape), **kw).to(device)
        if arch == "os_scaled":
            return build_vxmdense_scaled(tuple(inshape), flow_init_std=flow_init_std,
                                         flow_out_scale=flow_out_scale, seed=seed,
                                         **kw).to(device)
        return build_vxmdense_reinit(tuple(inshape), flow_init_std=flow_init_std,
                                     flow_out_scale=flow_out_scale, seed=seed,
                                     **kw).to(device)
    from models import vm_lib
    vm_lib.set_padding_mode(pad_mode)          # 自实现路径统一边界条件
    return UNet3D(int_steps=int_steps).to(device)


def forward_flow(model, x, arch: str):
    """
    返回 (flow_proj, warped_mr)。
    x: (B,2,D,H,W)，通道 0=CT(fixed)，1=MR(moving)。
    flow_proj 为本项目 (x,y,z) 体素序，供 vm_lib.warp 与导出使用。
    """
    ct, mr = x[:, 0:1], x[:, 1:2]
    if arch in ("os", "os_scaled", "os_reinit"):   # 三种都跑官方 VxmDense 前向
        from models.open_source_adapter import vxm_flow_to_project
        warped_mr, flow_vxm = model(mr, ct, registration=True)
        return vxm_flow_to_project(flow_vxm), warped_mr
    flow = model(x)
    return flow, warp(mr, flow, "bilinear")


def per_case_soft_dice(pred_oh, tgt_oh, weights=(1.0, 1.0, 1.0), eps=1e-5,
                       kidney_mask=None):
    """
    逐**病例**、逐器官算 soft Dice，再按器官权重聚合（交接文档 9）。
    pred_oh/tgt_oh: (B,4,D,H,W)。返回标量（batch 平均）。

    kidney_mask: 可选 (B,) 的 0/1 张量。为 0 的病例**把肾脏通道从 Dice 里摘掉**
    （审查 §14.2：001/002 的 CT 侧只有一个肾有标注、MR 侧两个肾都在，
    直接 Dice 监督可能鼓励网络压缩/移走多余肾脏）。这只改**训练监督**，
    不动验证集与官方评分规则。
    """
    w = torch.tensor([0.0, *weights], device=pred_oh.device, dtype=pred_oh.dtype)  # (4,)
    per_b = []
    for b in range(pred_oh.shape[0]):
        wb = w
        if kidney_mask is not None and float(kidney_mask[b]) == 0.0:
            wb = w.clone()
            wb[ORGANS[-1]] = 0.0                      # 器官 3 = 肾
        num = 2.0 * (pred_oh[b] * tgt_oh[b]).sum(dim=(1, 2, 3)) + eps      # (4,)
        den = pred_oh[b].sum(dim=(1, 2, 3)) + tgt_oh[b].sum(dim=(1, 2, 3)) + eps
        per_b.append(((num / den) * wb).sum() / wb.sum().clamp(min=1e-6))
    return torch.stack(per_b).mean()


def organ_dice(pred_lab, true_lab):
    out = {}
    for v in ORGANS:
        p, t = pred_lab == v, true_lab == v
        out[v] = None if (p.sum() + t.sum() == 0) else \
            float(2 * np.logical_and(p, t).sum() / (p.sum() + t.sum()))
    return out


@torch.no_grad()
def evaluate(model, ds, device, arch: str):
    model.eval()
    per_case = []
    for i in range(len(ds)):
        s = ds[i]
        x = s["x"].unsqueeze(0).to(device)
        flow, _ = forward_flow(model, x, arch)
        mrl = s["mr_lab"].unsqueeze(0).to(device).float()
        warped = warp(one_hot(mrl), flow, "bilinear").argmax(1)[0].cpu().numpy()
        true = s["ct_lab"][0].numpy()
        d = organ_dice(warped, true)
        vals = [v for v in d.values() if v is not None]
        per_case.append({"case": s["case"],
                         "dsc": float(np.mean(vals)) if vals else None,
                         "organs": {k: v for k, v in d.items()}})
    ok = [c["dsc"] for c in per_case if c["dsc"] is not None]
    srt = sorted(ok)
    k = max(1, int(np.ceil(0.3 * len(srt))))
    return {"mean": float(np.mean(ok)) if ok else None,
            "dsc30": float(np.mean(srt[:k])) if ok else None,
            "per_case": per_case}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--arch", default="os",
                    choices=["os", "os_scaled", "os_reinit", "ours"])
    ap.add_argument("--sim", default="ncc",
                    choices=["ncc", "mse", "mind", "ncc+mind", "none"])
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--w-dice", type=float, default=0.0)
    ap.add_argument("--w-sim", type=float, default=1.0)
    ap.add_argument("--w-smooth", type=float, default=1.0)
    ap.add_argument("--int-steps", type=int, default=0)
    ap.add_argument("--organ-w", default="1.0,1.5,1.5")
    ap.add_argument("--no-kidney-cases", default="",
                    help="逗号分隔：这些病例的训练 Dice **不监督肾脏通道**（审查 §14.2）")
    ap.add_argument("--aug-affine", type=float, default=1.0)
    ap.add_argument("--aug-elastic", type=float, default=1.0)
    # 「低概率强错位」增广（默认关闭 ⇒ 与旧行为逐位一致）：
    # 018 的折外失败是「从没见过 ~13 体素的大全局错位」。以概率 p 把增广强度
    # 抬到 heavy_scale 倍，把这条尾巴补进训练分布。仅影响训练监督，不动管线。
    ap.add_argument("--aug-heavy-p", type=float, default=0.0,
                    help="强错位样本的比例（0=关闭，与原行为一致）")
    ap.add_argument("--aug-heavy-scale", type=float, default=3.0,
                    help="强错位时把增广强度 s 放大到该倍数的随机分数（0~scale）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pad-mode", default="border", choices=["border", "zeros"],
                    help="边界填充（对照实验两边必须一致；官方默认 zeros）")
    ap.add_argument("--flow-init-std", type=float, default=0.02)
    ap.add_argument("--flow-out-scale", type=float, default=20.0)
    ap.add_argument("--smoke", type=int, default=0, help=">0 时只跑这么多轮（冒烟）")
    # 发散早停：I5L 配方（int_steps=5）约 1/3 的种子会在 ep~70 发散
    # （验证 mean 从 0.63 掉到 0.34 → 0.00，soft-Dice 恒 0）。
    # 设 --abort-after 60 后，若 ep≥60 时验证 mean < --abort-below 就立即停，
    # 退出码 3（供上层脚本换种子重试），不浪费剩下的训练预算。
    ap.add_argument("--abort-after", type=int, default=0,
                    help=">0 时启用发散早停：从该轮起检查验证分")
    ap.add_argument("--abort-below", type=float, default=0.30,
                    help="验证 mean 低于该值判定为发散（默认 0.30）")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = "cuda" if torch.cuda.is_available() else "cpu"

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    epochs = args.smoke if args.smoke > 0 else args.epochs

    tr_cases, va_cases = parse_cases(args.train), parse_cases(args.val)
    ds_tr = AlignedPairDataset(tr_cases, args.analysis, aug=True,
                               aug_affine=args.aug_affine,
                               aug_elastic=args.aug_elastic,
                               aug_heavy_p=args.aug_heavy_p,
                               aug_heavy_scale=args.aug_heavy_scale, preload=True)
    ds_va = AlignedPairDataset(va_cases, args.analysis, aug=False, preload=True)
    inshape = tuple(int(v) for v in ds_tr[0]["x"].shape[-3:])

    organ_w = tuple(float(v) for v in args.organ_w.split(","))
    no_kidney = {norm_case(c) for c in args.no_kidney_cases.split(",") if c.strip()}
    model = build_model(args.arch, inshape, args.int_steps, device,
                        pad_mode=args.pad_mode,
                        flow_init_std=args.flow_init_std,
                        flow_out_scale=args.flow_out_scale,
                        seed=args.seed)
    mind = MIND().to(device)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1),
                                                       eta_min=args.lr * 0.05)

    # 🔴 RNG 分流（审查 §6.2）：模型初始化与「增广/采样」用**两条独立的随机流**。
    # 否则不同架构初始化消耗的随机数不同（os 的 Unet 与 ours 的 UNet3D 层数/顺序
    # 都不一样），留给增广和 shuffle 的随机数序列也随之不同，"只改架构、其余全同"
    # 就不成立。这里在模型建好之后重播一条**只由 seed 决定**的增广流。
    AUG_SALT = 0x9E3779B1
    aug_seed = (int(args.seed) ^ AUG_SALT) & 0x7FFFFFFF
    torch.manual_seed(aug_seed)
    gen = torch.Generator().manual_seed(aug_seed)     # DataLoader shuffle 专用

    cfg = vars(args).copy()
    # 🔴 2026-10-17 P0-1：checkpoint 要与**预处理算法**绑定，不是与"这批数据"绑定。
    #    旧版把 preproc_version 误记成目录名，且指纹是整张 _meta.json 的哈希
    #    （含 cases/n_cases）⇒ 测试集一进来指纹必变、推理被误拒。
    #    现在：算法指纹（数据无关）作为主判据；目录名另存 preproc_cache_name。
    _meta = read_meta(Path(args.analysis)) or {}
    _algo = _meta.get("algo_sha256") or (algo_fingerprint(_meta) if _meta else None)
    cfg.update({"inshape": list(inshape), "n_params": n_par, "device": device,
                "aug_seed": aug_seed,
                "preproc_version": _meta.get("preproc_version") or Path(args.analysis).name,
                "preproc_cache_name": Path(args.analysis).name,
                "preproc_algo_sha256": _algo,
                "preproc_meta_sha256": _sha256_of(Path(args.analysis) / "_meta.json")})
    with open(out / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1, ensure_ascii=False)

    print(f"[{args.arch}] 设备={device} 参数={n_par/1e6:.2f}M "
          f"训练={len(tr_cases)} 验证={len(va_cases)} inshape={inshape}")
    print(f"损失 w_dice={args.w_dice} w_sim={args.w_sim}({args.sim}) "
          f"w_smooth={args.w_smooth} int_steps={args.int_steps} 轮数={epochs} "
          f"pad={args.pad_mode} seed={args.seed} aug_seed={aug_seed}")
    print("-" * 78)

    loader = torch.utils.data.DataLoader(ds_tr, batch_size=args.batch, shuffle=True,
                                         num_workers=0, drop_last=False,
                                         generator=gen)
    best = {"mean": -1.0, "epoch": -1}
    hist, t0 = [], time.time()

    for ep in range(1, epochs + 1):
        model.train()
        acc = {"dice": 0.0, "sim": 0.0, "sm": 0.0, "n": 0}
        for s in loader:
            x = s["x"].to(device)
            ctl = s["ct_lab"].to(device).float()
            mrl = s["mr_lab"].to(device).float()

            flow, mr_w = forward_flow(model, x, args.arch)

            loss = torch.zeros((), device=device)
            if args.w_dice > 0:
                km = None
                if no_kidney:
                    names = s["case"]
                    if isinstance(names, str):
                        names = [names]
                    km = torch.tensor([0.0 if str(n) in no_kidney else 1.0
                                       for n in names], device=device)
                d = per_case_soft_dice(warp(one_hot(mrl), flow, "bilinear"),
                                       one_hot(ctl), organ_w, kidney_mask=km)
                loss = loss + args.w_dice * (1.0 - d)
                acc["dice"] += float(d.detach())
            if args.sim != "none" and args.w_sim > 0:
                ct_h = F.avg_pool3d(x[:, 0:1], 2)
                mr_h = F.avg_pool3d(mr_w, 2)
                if args.sim == "mind":
                    l_sim = mind_loss(ct_h, mr_h, mind)
                elif args.sim == "ncc":
                    l_sim = ncc_loss(ct_h, mr_h, win=5)
                elif args.sim == "mse":
                    l_sim = F.mse_loss(ct_h, mr_h)
                else:                                   # ncc+mind：两项相加
                    l_sim = (ncc_loss(ct_h, mr_h, win=5)
                             + mind_loss(ct_h, mr_h, mind))
                loss = loss + args.w_sim * l_sim
                acc["sim"] += float(l_sim.detach())
            if args.w_smooth > 0:
                l_sm = grad_smooth(flow) + bend_energy(flow)
                loss = loss + args.w_smooth * l_sm
                acc["sm"] += float(l_sm.detach())

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            acc["n"] += 1
        sched.step()

        if ep % 10 == 0 or ep == 1 or ep == epochs:
            ev = evaluate(model, ds_va, device, args.arch)
            n = max(acc["n"], 1)
            m_txt = "--" if ev["mean"] is None else f"{ev['mean']:.4f}"
            d30_txt = "--" if ev["dsc30"] is None else f"{ev['dsc30']:.4f}"
            print(f"ep{ep:4d} | dice {acc['dice']/n:.4f} sim {acc['sim']/n:.4f} "
                  f"sm {acc['sm']/n:.4f} | 验证 mean {m_txt} DSC30 {d30_txt} "
                  f"| {time.time()-t0:.0f}s", flush=True)
            hist.append({"epoch": ep, "val_mean": ev["mean"], "val_dsc30": ev["dsc30"],
                         "per_case": ev["per_case"]})
            with open(out / "history.json", "w", encoding="utf-8") as f:
                json.dump(hist, f, indent=1, ensure_ascii=False)
            if ev["mean"] is not None and ev["mean"] > best["mean"]:
                best = {"mean": ev["mean"], "dsc30": ev["dsc30"], "epoch": ep}
                torch.save({"model": model.state_dict(), "args": cfg, "best": best},
                           out / "best.pt")
            # 发散早停：验证分塌陷 ⇒ 立刻停，退出码 3，交给上层换种子重试
            if (args.abort_after > 0 and ep >= args.abort_after
                    and ev["mean"] is not None and ev["mean"] < args.abort_below):
                torch.save({"model": model.state_dict(), "args": cfg, "best": best},
                           out / "diverged.pt")
                print(f"!! 发散早停：ep{ep} 验证 mean {ev['mean']:.4f} "
                      f"< {args.abort_below}（最佳仍为 ep{best['epoch']} "
                      f"{best['mean']:.4f}）→ 退出码 3", flush=True)
                print(f"总耗时 {(time.time()-t0)/60:.1f} 分钟（发散中止）→ {out}",
                      flush=True)
                return 3

    torch.save({"model": model.state_dict(), "args": cfg, "best": best},
               out / "last.pt")
    print("-" * 78)
    print(f"最佳: ep{best['epoch']} 验证 mean {best['mean']:.4f} "
          f"DSC30 {best.get('dsc30', float('nan')):.4f}")
    print(f"总耗时 {(time.time()-t0)/60:.1f} 分钟 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
