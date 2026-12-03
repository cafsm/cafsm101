# -*- coding: utf-8 -*-
"""
训练形变配准网络（弱监督）。

监督信号
--------
    1) 标签 Dice   —— 训练集有标签，直接监督器官对齐（推理时不用标签）
    2) 局部 NCC    —— CT 与 warp 后 MR 的图像相似度（跨模态比 MSE 稳）
    3) 形变平滑    —— 抑制不合理的折叠

为什么是弱监督而非无监督：本任务最终评的是器官 DSC，
有标签不用是浪费；而测试集无标签，推理阶段只用图像，合规。

用法
----
    python 02_code/models/vm_train.py \
        --analysis 01_data/analysis \
        --train 001,002,...,016 --val 017,...,024 \
        --epochs 400 --batch 2 --out 06_tmp/vm_v1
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
from models.vm_lib import (  # noqa: E402
    AlignedPairDataset, MIND, ORGANS, UNet3D, bend_energy, grad_smooth,
    mind_loss, ncc_loss, one_hot, soft_dice, warp,
)

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def norm_case(c):
    c = c.strip()
    return c if c.startswith("pair_") else f"pair_{c.zfill(3)}"


def parse_cases(s):
    return [norm_case(c) for c in s.split(",") if c.strip()]


def organ_dice(pred_lab, true_lab, case_organs):
    """pred/true: (D,H,W) 整数。返回各器官 dice（无则该器官为 None）。"""
    out = {}
    for v in ORGANS:
        p = pred_lab == v
        t = true_lab == v
        if p.sum() + t.sum() == 0:
            out[v] = None
        else:
            out[v] = float(2 * np.logical_and(p, t).sum() / (p.sum() + t.sum()))
    return out


@torch.no_grad()
def evaluate(model, ds, device, batch: int):
    model.eval()
    per_case = []
    for i in range(len(ds)):
        s = ds[i]
        x = s["x"].unsqueeze(0).to(device)
        flow = model(x)
        mrl = s["mr_lab"].unsqueeze(0).to(device).float()
        warped = warp(one_hot(mrl), flow, "bilinear").argmax(1)[0].cpu().numpy()
        true = s["ct_lab"][0].numpy()
        d = organ_dice(warped, true, None)
        vals = [v for v in d.values() if v is not None]
        per_case.append({"case": s["case"], "dsc": float(np.mean(vals)) if vals else None,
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
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4, help="Adam 权重衰减")
    ap.add_argument("--w-dice", type=float, default=1.0)
    ap.add_argument("--sim", default="mind", choices=["mind", "ncc", "none"],
                    help="图像相似度项：mind(跨模态首选) / ncc / none")
    ap.add_argument("--w-ncc", type=float, default=2.0, help="相似度项权重")
    ap.add_argument("--w-smooth", type=float, default=1.0)
    ap.add_argument("--organ-w", default="1.0,1.5,1.5",
                    help="肝/脾/肾 的 Dice 权重（小器官可加权）")
    ap.add_argument("--aug-affine", type=float, default=1.0)
    ap.add_argument("--aug-elastic", type=float, default=1.0)
    ap.add_argument("--aug-trans", type=float, default=1.0,
                    help="随机平移增广的额外倍率（1.0=原 ±6 体素）")
    ap.add_argument("--int-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True       # 固定 128³ 输入，benchmark 有正收益
    device = "cuda" if torch.cuda.is_available() else "cpu"

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tr_cases, va_cases = parse_cases(args.train), parse_cases(args.val)
    ds_tr = AlignedPairDataset(tr_cases, args.analysis, aug=True,
                               aug_affine=args.aug_affine,
                               aug_elastic=args.aug_elastic,
                               aug_trans=args.aug_trans, preload=True)
    ds_va = AlignedPairDataset(va_cases, args.analysis, aug=False, preload=True)

    organ_w = tuple(float(v) for v in args.organ_w.split(","))

    model = UNet3D(int_steps=args.int_steps).to(device)
    mind = MIND().to(device)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=args.lr,
                           weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs,
                                                       eta_min=args.lr * 0.05)

    print(f"设备={device}  参数={n_par/1e6:.2f}M  "
          f"训练={len(tr_cases)}例 验证={len(va_cases)}例")
    print(f"损失权重 dice={args.w_dice} ncc={args.w_ncc} smooth={args.w_smooth} "
          f"器官权重={organ_w}  增广 affine={args.aug_affine} elastic={args.aug_elastic} trans={args.aug_trans}")
    print("-" * 78)

    loader = torch.utils.data.DataLoader(ds_tr, batch_size=args.batch, shuffle=True,
                                         num_workers=0, drop_last=False)
    best = {"mean": -1.0, "epoch": -1}
    t_start = time.time()
    hist = []

    for ep in range(1, args.epochs + 1):
        model.train()
        acc = {"dice": 0.0, "ncc": 0.0, "smooth": 0.0, "n": 0}
        for s in loader:
            x = s["x"].to(device)
            ctl = s["ct_lab"].to(device).float()
            mrl = s["mr_lab"].to(device).float()

            flow = model(x)
            mr_w = warp(x[:, 1:2], flow, "bilinear")

            # 🔴 必须先把形变场作用到 MR 标签上！
            # （曾经写成 soft_dice(one_hot(mrl), ...) —— 那与 flow 无关，
            #   Dice 项梯度恒为 0，网络等于没被 Dice 监督过。）
            mr_lab_w = warp(one_hot(mrl), flow, "bilinear")
            d = soft_dice(mr_lab_w, one_hot(ctl), organ_w)
            l_dice = 1.0 - d
            # 相似度在半分辨率上算：省显存，且多尺度更稳
            ct_h = F.avg_pool3d(x[:, 0:1], 2)
            mr_h = F.avg_pool3d(mr_w, 2)
            if args.sim == "mind":
                l_ncc = mind_loss(ct_h, mr_h, mind)
            elif args.sim == "ncc":
                l_ncc = ncc_loss(ct_h, mr_h, win=5)
            else:
                l_ncc = torch.zeros((), device=device)
            l_sm = grad_smooth(flow) + bend_energy(flow)

            loss = (args.w_dice * l_dice + args.w_ncc * l_ncc
                    + args.w_smooth * l_sm)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            acc["dice"] += float(d.detach())
            acc["ncc"] += float(l_ncc.detach())          # mind: MSE；ncc: 1-cc
            acc["smooth"] += float(l_sm.detach())
            acc["n"] += 1
        sched.step()

        if ep % 10 == 0 or ep == 1 or ep == args.epochs:
            ev = evaluate(model, ds_va, device, args.batch)
            n = max(acc["n"], 1)
            dt = time.time() - t_start
            print(f"ep{ep:4d} | dice {acc['dice']/n:.4f} ncc {acc['ncc']/n:.3f} "
                  f"sm {acc['smooth']/n:.4f} | 验证 mean {ev['mean']:.4f} "
                  f"DSC30 {ev['dsc30']:.4f} | {dt:.0f}s", flush=True)
            hist.append({"epoch": ep, "train_dice": acc["dice"] / n,
                         "val_mean": ev["mean"], "val_dsc30": ev["dsc30"],
                         "per_case": ev["per_case"]})
            if ev["mean"] is not None and ev["mean"] > best["mean"]:
                best = {"mean": ev["mean"], "dsc30": ev["dsc30"], "epoch": ep}
                torch.save({"model": model.state_dict(), "args": vars(args),
                            "best": best}, out / "best.pt")
            with open(out / "history.json", "w", encoding="utf-8") as f:
                json.dump(hist, f, indent=1, ensure_ascii=False)

    torch.save({"model": model.state_dict(), "args": vars(args), "best": best},
               out / "last.pt")
    print("-" * 78)
    print(f"最佳: ep{best['epoch']}  验证 mean {best['mean']:.4f}  "
          f"DSC30 {best.get('dsc30', float('nan')):.4f}")
    print(f"总耗时 {(time.time()-t_start)/60:.1f} 分钟 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
