# -*- coding: utf-8 -*-
"""
辅助未配对数据的统一读取入口（**自动应用排除清单**）。

为什么要有这一层
----------------
`01_data/extra` 里可能有**静默损坏**的文件（gzip 截断但 SimpleITK 照样能读出图，
数据被补零/夹垃圾）。任何直接 `glob("*.nii.gz")` 的脚本都会不知不觉吃进坏样本。
因此辅助数据一律经本模块读取，由它统一跳过 `01_data/extra/EXCLUDE.txt` 里的条目。

用法（库）
----------
    from data.aux_data import list_aux, load_exclusions
    cases = list_aux("CT")          # 已剔除坏件，返回 [{'id','img','seg'}, ...]

用法（命令行自检）
------------------
    python 02_code/data/aux_data.py            # 打印两个模态的可用数量与标签统计
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parents[2]
EXTRA = ROOT / "01_data" / "extra"
EXCLUDE_FILE = EXTRA / "EXCLUDE.txt"
SUBDIR = {"CT": "CT/ct", "MR": "MR/mr"}

# 🔴 辅助数据的标签语义（**实测判定**，2026-10-11，两模态各 8 例投票：
#    肝=1 全票、右肾=3 全票/7票、脾=2 6/7票、左肾=4 5/7票）：
#      1=肝  2=脾  3=右肾  4=左肾
#    与项目 `label_map.REMAP["bcv"]` 一致；转成项目统一编码即 **把 4 并入 3**。
#    ⚠️ 不要用 label_map.subset_of()：它只认编号 1–24，辅助数据编号到 0080。
AUX_REMAP = {0: 0, 1: 1, 2: 2, 3: 3, 4: 3}


def remap_aux(arr: np.ndarray) -> np.ndarray:
    """把辅助数据标签转成项目统一编码（0背景/1肝/2脾/3肾）。"""
    out = np.zeros_like(arr, dtype=np.uint8)
    for src, dst in AUX_REMAP.items():
        out[arr == src] = dst
    return out


def load_exclusions() -> set[str]:
    """返回被排除的条目集合，元素形如 'CT/0036'（大写模态 + 原样编号）。"""
    if not EXCLUDE_FILE.exists():
        return set()
    out = set()
    for line in EXCLUDE_FILE.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.add(line.replace("\\", "/").upper())
    return out


def list_aux(modality: str, apply_exclusions: bool = True) -> list[dict]:
    """列出某模态可用的辅助病例（图像+标签成对）。已剔除排除清单里的条目。"""
    modality = modality.upper()
    if modality not in SUBDIR:
        raise ValueError(f"modality 必须是 CT 或 MR，收到 {modality}")
    d = EXTRA / SUBDIR[modality]
    ex = load_exclusions() if apply_exclusions else set()

    by_id: dict[str, dict] = {}
    for f in sorted(d.glob("*.nii*")):
        n = f.name.lower()
        if n.startswith("img"):
            cid = f.name.split("_")[0][3:]
            by_id.setdefault(cid, {})["img"] = f
        elif n.startswith("seg"):
            cid = f.name.split("_")[0][3:]
            by_id.setdefault(cid, {})["seg"] = f

    out = []
    for cid, fs in sorted(by_id.items()):
        if "img" not in fs or "seg" not in fs:
            continue
        if f"{modality}/{cid}".upper() in ex:
            continue
        out.append({"id": cid, "img": fs["img"], "seg": fs["seg"]})
    return out


def report() -> int:
    ex = load_exclusions()
    print(f"排除清单：{EXCLUDE_FILE.relative_to(ROOT)}  → {sorted(ex) if ex else '（空）'}")
    for mod in ("CT", "MR"):
        raw = list_aux(mod, apply_exclusions=False)
        use = list_aux(mod, apply_exclusions=True)
        print(f"\n== {mod} ==  原始 {len(raw)} 例 → 可用 {len(use)} 例"
              f"（剔除 {len(raw)-len(use)}：{[c['id'] for c in raw if c not in use]}）")
        # 标签统计 + 各标签的体积与质心（用来判定标签语义）
        tot = {}
        for c in use[:12]:
            a = sitk.GetArrayFromImage(sitk.ReadImage(str(c["seg"])))
            for v in np.unique(a):
                v = int(v)
                if v == 0:
                    continue
                tot.setdefault(v, []).append(int((a == v).sum()))
        for v in sorted(tot):
            arr = np.array(tot[v])
            print(f"   标签 {v}: 出现于 {len(arr)}/{min(12,len(use))} 例，"
                  f"体素中位 {int(np.median(arr))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(report())
