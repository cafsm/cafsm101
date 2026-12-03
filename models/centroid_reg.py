# -*- coding: utf-8 -*-
"""
器官质心回归器：输入体积图像 → 输出肝/脾/肾的质心坐标。

动机（见 04_report/19_下一步_器官质心先验.md）
--------------------------------------------
全局配准后仍存在一个**图像相似度看不见的系统性偏移**（实测全在 z 向）。
CT/MR 共用「分析网格」（96³@4mm，身体最宽层段质心定中心）后，
两模态的器官质心之差**就是**残余错位（`06_tmp/_centroid_delta_probe.py` 实测：
017–024 肝 dz 均值 +8.8mm、脾 +20.4mm、肾 +12.4mm，全为正，但个体差异大）。
⇒ 用图像**预测**两边的质心，相减即得该逐例平移，可用于纠正全局配准输出。

合规
----
只用主办方数据；推理时不接触任何标签；不用任何医学预训练权重（随机初始化）。

标签定义
--------
每个 (case, modality) 的器官质心 = 该器官在 **96³ 分析网格** 上的体素质心，
归一化到 [-1,1]（idx/(SIZE-1)*2-1）。CT/MR 共用同一网格，故两边标签可直接相减。
缺失器官 → 该器官 label 置 0，presence 置 0（损失里被 mask 掉）。

用法
----
    # 训练（默认：train=001-016 / val=017-024，即"最像测试集"的折外口径）
    python 02_code/models/centroid_reg.py train \
        --analysis 01_data/analysis_imageonly_v1 \
        --train 001,002,...,016 --val 017,018,...,024 \
        --epochs 200 --seed 42 --out 06_tmp/centroid_reg_f1

    # 推理
    python 02_code/models/centroid_reg.py infer \
        --analysis <dir> --ckpt <ckpt.pt> --cases 017,018 --modality both --out <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

SIZE = 96
SPACING = 4.0
ORGANS = (1, 2, 3)                      # 1肝 2脾 3肾(+ 左右合并)
ORGAN_W = (1.0, 1.5, 1.5)               # DSC30 导向：脾/肾小器官权重更高


# ---------------------------------------------------------------- 数据
def norm_case(c: str) -> str:
    c = str(c).strip()
    if not c:
        return c
    if c.startswith("pair_") or c.startswith("aux"):
        return c
    return f"pair_{int(c):03d}" if c.isdigit() else c


def _index_dirs(dirs) -> dict:
    """扫描一个或多个分析目录，返回 {case: {modality: (img_p, lab_p)}}。"""
    idx: dict = {}
    for d in dirs:
        d = Path(d)
        if not d.is_dir():
            continue
        for p in d.glob("*_??.npy"):          # 形如 X_ct.npy / X_mr.npy
            stem = p.name[:-4]
            for m in ("ct", "mr"):
                if stem.endswith(f"_{m}"):
                    case = stem[: -len(m) - 1]
                    lab = d / f"{case}_{m}lab.npy"
                    if lab.exists():
                        idx.setdefault(case, {})[m] = (p, lab)
    return idx


def norm_idx_to_coord(idx: np.ndarray) -> np.ndarray:
    """体素索引 (z,y,x) → [-1,1] 归一化坐标。"""
    return (idx / (SIZE - 1)) * 2.0 - 1.0


def coord_to_mm(coord: np.ndarray) -> np.ndarray:
    """[-1,1] 归一化坐标 → 相对网格中心的物理 mm 偏移。"""
    return coord * (SIZE - 1) / 2.0 * SPACING


class CentroidSet(torch.utils.data.Dataset):
    """一个样本 = (case, modality)。输入图像，监督 = 3 器官归一化质心 + presence。"""

    def __init__(self, analysis, cases, modalities=None, train=False,
                 aug_strength=1.0):
        dirs = analysis if isinstance(analysis, (list, tuple)) else [analysis]
        self.train = train
        self.aug = aug_strength
        index = _index_dirs(dirs)
        mods = tuple(modalities) if modalities else None
        self.items = []                 # (case, modality, img_path, lab_path)
        for case in cases:
            have = index.get(case)
            if not have:
                continue
            for m, (ip, lp) in sorted(have.items()):
                if mods is None or m in mods:
                    self.items.append((case, m, ip, lp))
        if not self.items:
            raise SystemExit(f"没有找到任何样本：cases={cases} dirs={dirs}")
        self.got = {}                   # 缓存坐标标签

    def _labels(self, case, m, lab_p):
        key = (case, m)
        if key in self.got:
            return self.got[key]
        lab = np.load(lab_p)
        coord = np.zeros((len(ORGANS), 3), dtype=np.float32)
        pres = np.zeros(len(ORGANS), dtype=np.float32)
        for i, v in enumerate(ORGANS):
            msk = lab == v
            if msk.sum() >= 20:                     # 太小的连通块不可信
                idx = np.array(np.nonzero(msk), dtype=np.float64).mean(axis=1)  # (z,y,x)
                coord[i] = norm_idx_to_coord(idx)
                pres[i] = 1.0
        self.got[key] = (coord, pres)
        return coord, pres

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        case, m, img_p, lab_p = self.items[i]
        img = np.load(img_p).astype(np.float32)                       # (z,y,x)
        coord, pres = self._labels(case, m, lab_p)

        x = torch.from_numpy(img)[None]                                # (1,z,y,x)
        if self.train and self.aug > 0:
            a = self.aug
            x = x + torch.randn_like(x) * 0.02 * a                     # 噪声
            x = x * (1.0 + (torch.rand(1).item() - 0.5) * 0.2 * a)     # 强度缩放
            x = x + (torch.rand(1).item() - 0.5) * 0.1 * a             # 强度平移
            x = x.clamp(0.0, 1.0)
        return {"x": x, "coord": torch.from_numpy(coord),
                "pres": torch.from_numpy(pres), "case": f"{case}_{m}"}


# ---------------------------------------------------------------- 模型
class CentroidNet(nn.Module):
    """小 3D CNN：5 层 stride-2 下采样到 3³，全局池化 → 回归头。"""

    def __init__(self, width=16):
        super().__init__()
        w = width
        def blk(ci, co):
            return nn.Sequential(
                nn.Conv3d(ci, co, 3, stride=2, padding=1), nn.InstanceNorm3d(co),
                nn.LeakyReLU(0.1, inplace=True),
                nn.Conv3d(co, co, 3, padding=1), nn.InstanceNorm3d(co),
                nn.LeakyReLU(0.1, inplace=True))
        self.enc = nn.Sequential(blk(1, w), blk(w, w * 2), blk(w * 2, w * 4),
                                 blk(w * 4, w * 4))
        self.fc = nn.Sequential(nn.Linear(w * 4, w * 4), nn.LeakyReLU(0.1, inplace=True))
        self.head_coord = nn.Linear(w * 4, len(ORGANS) * 3)
        self.head_pres = nn.Linear(w * 4, len(ORGANS))

    def forward(self, x):
        h = self.enc(x)
        h = F.adaptive_avg_pool3d(h, 1).flatten(1)
        h = self.fc(h)
        return self.head_coord(h).view(-1, len(ORGANS), 3), self.head_pres(h)


# ---------------------------------------------------------------- 损失/评估
def loss_fn(pred_c, pred_p, gt_c, gt_p):
    w = gt_p.unsqueeze(-1)                                   # presence 即 mask
    w = w * torch.tensor(ORGAN_W, device=gt_p.device).view(1, -1, 1)
    l1 = (F.l1_loss(pred_c, gt_c, reduction="none") * w).sum() / w.sum().clamp_min(1e-6)
    bce = F.binary_cross_entropy_with_logits(pred_p, gt_p)
    return l1 + 0.2 * bce, l1.detach(), bce.detach()


@torch.no_grad()
def evaluate(model, ds, device):
    model.eval()
    errs = {v: [] for v in ORGANS}
    pres_tp = [0, 0]
    for s in torch.utils.data.DataLoader(ds, batch_size=2):
        x = s["x"].to(device)
        pc, pp = model(x)
        pc = pc.cpu(); pp = pp.sigmoid().cpu()
        for i, name in enumerate(s["case"]):
            for j, v in enumerate(ORGANS):
                if s["pres"][i, j] > 0.5:
                    e = (pc[i, j] - s["coord"][i, j]) * torch.tensor(
                        (SIZE - 1) / 2 * SPACING)
                    errs[v].append(float(e.norm()))
                    pres_tp[0] += int(pp[i, j] > 0.5)
                    pres_tp[1] += 1
    out = {}
    for v, name in zip(ORGANS, ("肝", "脾", "肾")):
        if errs[v]:
            arr = np.array(errs[v])
            out[name] = {"n": len(arr), "mean_mm": float(arr.mean()),
                         "median_mm": float(np.median(arr)),
                         "max_mm": float(arr.max())}
    out["presence_acc"] = pres_tp[0] / max(pres_tp[1], 1)
    allerr = np.array([e for v in ORGANS for e in errs[v]])
    out["overall_mean_mm"] = float(allerr.mean()) if allerr.size else None
    return out


def parse_cases(s, dirs=None):
    """逗号分隔的病例列表；token 形如 '@<目录>' 时展开为该目录下全部病例。"""
    out = []
    for tok in str(s).split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok.startswith("@") and dirs is not None:
            d = Path(tok[1:])
            out.extend(sorted(_index_dirs([d]).keys()))
        else:
            out.append(norm_case(tok))
    return out


# ---------------------------------------------------------------- 主流程
def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--analysis", required=True)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--width", type=int, default=16)

    t = sub.add_parser("train")
    common(t)
    t.add_argument("--train", required=True)
    t.add_argument("--val", required=True)
    t.add_argument("--epochs", type=int, default=200)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--aug", type=float, default=1.0)
    t.add_argument("--out", required=True)

    i = sub.add_parser("infer")
    common(i)
    i.add_argument("--ckpt", required=True)
    i.add_argument("--cases", required=True)
    i.add_argument("--modality", default="both", choices=["ct", "mr", "both"])
    i.add_argument("--out", required=True)

    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    analysis = [Path(p) for p in str(args.analysis).split(",") if p.strip()]

    if args.cmd == "infer":
        ck = torch.load(args.ckpt, map_location=device, weights_only=False)
        model = CentroidNet(width=ck.get("args", {}).get("width", args.width)).to(device)
        model.load_state_dict(ck["model"]); model.eval()
        mods = ("ct", "mr") if args.modality == "both" else (args.modality,)
        ds = CentroidSet(analysis, parse_cases(args.cases, analysis), mods, train=False)
        out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
        res = {}
        with torch.no_grad():
            for k in range(len(ds)):
                s = ds[k]
                pc, pp = model(s["x"][None].to(device))
                res[s["case"]] = {
                    "coord": [[round(float(v), 4) for v in row] for row in pc[0].cpu()],
                    "coord_mm": [[round(float(v), 2) for v in row]
                                 for row in coord_to_mm(pc[0].cpu().numpy())],
                    "presence": [round(float(v), 3) for v in pp[0].sigmoid().cpu()],
                    "gt_mm": [[round(float(v), 2) for v in row]
                              for row in coord_to_mm(s["coord"].numpy())],
                }
        (out / "predictions.json").write_text(
            json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"已写出 {len(res)} 个预测 → {out/'predictions.json'}")
        return 0

    # ---- train ----
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    tr = CentroidSet(analysis, parse_cases(args.train, analysis), train=True,
                     aug_strength=args.aug)
    va = CentroidSet(analysis, parse_cases(args.val, analysis), train=False)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    model = CentroidNet(width=args.width).to(device)
    npar = sum(p.numel() for p in model.parameters())
    print(f"[centroid_reg] 设备={device} 参数={npar/1e6:.3f}M "
          f"训练样本={len(tr)} 验证样本={len(va)}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loader = torch.utils.data.DataLoader(tr, batch_size=2, shuffle=True, num_workers=0)

    best = {"overall_mean_mm": 1e9, "epoch": -1}
    hist, t0 = [], time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        acc, n = 0.0, 0
        for s in loader:
            x = s["x"].to(device)
            gt_c = s["coord"].to(device); gt_p = s["pres"].to(device)
            pc, pp = model(x)
            loss, l1, _ = loss_fn(pc, pp, gt_c, gt_p)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            acc += float(l1); n += 1
        sched.step()
        if ep % 10 == 0 or ep == 1 or ep == args.epochs:
            ev = evaluate(model, va, device)
            print(f"ep{ep:4d} | train_l1 {acc/max(n,1):.4f} | val 误差(mm) "
                  f"总体 {ev.get('overall_mean_mm')} 肝 {ev.get('肝',{}).get('mean_mm')} "
                  f"脾 {ev.get('脾',{}).get('mean_mm')} 肾 {ev.get('肾',{}).get('mean_mm')} "
                  f"| presence {ev['presence_acc']:.3f} | {time.time()-t0:.0f}s", flush=True)
            hist.append({"epoch": ep, **ev})
            (out / "history.json").write_text(json.dumps(hist, indent=1, ensure_ascii=False),
                                              encoding="utf-8")
            if ev.get("overall_mean_mm") is not None and ev["overall_mean_mm"] < best["overall_mean_mm"]:
                best = {"overall_mean_mm": ev["overall_mean_mm"], "epoch": ep}
                torch.save({"model": model.state_dict(), "args": vars(args), "best": best},
                           out / "best.pt")
    torch.save({"model": model.state_dict(), "args": vars(args), "best": best}, out / "last.pt")
    print(f"最佳 ep{best['epoch']} 总体误差 {best['overall_mean_mm']:.2f} mm "
          f"| 耗时 {(time.time()-t0)/60:.1f} 分钟 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
