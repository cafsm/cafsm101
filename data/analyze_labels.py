# -*- coding: utf-8 -*-
"""
标签语义分析 —— 用解剖学特征反推「哪个标签值是哪个器官」。

判别依据（不依赖任何主观猜测）：
  1. **肾脏是成对的** → 连通域数量 = 2（左右各一）；肝、脾是单块（1 个）或 0 个
  2. **肝脏最大** → 成人肝 ≈ 1200–1600 cm³
  3. **脾脏中等** → 成人脾 ≈ 100–250 cm³
  4. **肾脏最小且左右对称** → 单肾 ≈ 100–200 cm³，两个连通域左右分布
  5. 位置先验：肝在右侧（患者右）、脾在左侧、双肾靠后（腹膜后）

用法：
    python code/data/analyze_labels.py --root "G:/algo_contest/01_data/train" --cases 009,010,011
    python code/data/analyze_labels.py --root ... --all
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def analyze(path: Path) -> tuple[list[dict], tuple]:
    img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(img)          # 轴序 (z, y, x)
    sx, sy, sz = img.GetSpacing()              # spacing 顺序 (x, y, z)
    vox_mm3 = sx * sy * sz
    nz, ny, nx = arr.shape

    rows = []
    for v in sorted(set(np.unique(arr).tolist()) - {0}):
        m = (arr == v)
        vol = m.sum() * vox_mm3 / 1000.0        # cm³

        lab, ncomp = ndimage.label(m)
        sizes = sorted(
            (int(s) for s in ndimage.sum(m, lab, range(1, ncomp + 1))),
            reverse=True,
        )

        # 各连通域的质心（体素索引 z,y,x）
        comps = []
        for c in range(1, ncomp + 1):
            cm = ndimage.center_of_mass(lab == c)
            comps.append((int(sizes[c - 1]), tuple(round(x, 1) for x in cm)))

        cz, cy, cx = ndimage.center_of_mass(m)
        total = sum(sizes) or 1
        rows.append({
            "value": v,
            "vol_cm3": round(vol, 1),
            "n_comp": ncomp,
            "frac_main": round(sizes[0] / total, 3) if sizes else 1.0,
            "comp_sizes": sizes[:4],
            "centroid_zyx": (round(cz, 1), round(cy, 1), round(cx, 1)),
            "rel_x": round(cx / max(nx - 1, 1), 2),   # 0=一侧 1=另一侧
            "rel_z": round(cz / max(nz - 1, 1), 2),   # 0=下 1=上
            "comps": comps[:4],
        })

    return rows, (nz, ny, nx, (round(sx, 2), round(sy, 2), round(sz, 2)))


def verdict(rows: list[dict]) -> str:
    """根据解剖先验给出判断。"""
    if not rows:
        return "  无标签"
    by_vol = sorted(rows, key=lambda r: -r["vol_cm3"])
    names = {}
    notes = []

    # 判据 1：成对且两块大小接近 -> 双肾（肝脾即使有零星碎块，主块占比也 >0.9）
    paired = [r for r in rows if r["n_comp"] >= 2 and r["frac_main"] < 0.85]
    for r in paired:
        names[r["value"]] = "肾(成对)"
        notes.append(f"值{r['value']}：{r['n_comp']} 个连通域、主块仅占 {r['frac_main']:.0%} → 成对器官，高度疑似双肾")

    singles = [r for r in by_vol if r["value"] not in names]

    # 判据 2：剩余单块中最大的 -> 肝
    if singles:
        names[singles[0]["value"]] = "肝(最大单块)"
        notes.append(f"值{singles[0]['value']}：{singles[0]['vol_cm3']} cm³，剩余中最大 → 高度疑似肝"
                     f"（成人肝参考 1200–1600 cm³）")
    # 判据 3：次大的单块 -> 脾
    if len(singles) > 1:
        names[singles[1]["value"]] = "脾(次大单块)"
        notes.append(f"值{singles[1]['value']}：{singles[1]['vol_cm3']} cm³ → 高度疑似脾"
                     f"（成人脾参考 100–250 cm³；明显偏大可能是脾大）")

    lines = []
    for r in rows:
        g = names.get(r["value"], "?")
        side = "居中" if 0.42 <= r["rel_x"] <= 0.58 else ("偏一侧(x小)" if r["rel_x"] < 0.42 else "偏另一侧(x大)")
        lines.append(
            f"  值 {r['value']}: {r['vol_cm3']:>8.1f} cm³ | 连通域 {r['n_comp']} 个"
            f"(主块{r['frac_main']:.0%}) {r['comp_sizes']} | "
            f"质心 rel_x={r['rel_x']}({side}) rel_z={r['rel_z']} → {g}"
        )
    return "\n".join(lines) + ("\n    依据: " + " ; ".join(notes) if notes else "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--cases", default=None, help="逗号分隔，如 009,010")
    ap.add_argument("--all", action="store_true", help="分析全部病例")
    ap.add_argument("--glob", default=None,
                    help="标签文件名通配（默认自动找含 label/seg 的）")
    args = ap.parse_args()

    root = Path(args.root)
    cases = sorted(p.name for p in root.iterdir() if p.is_dir())
    if args.cases:
        want = {c.strip().zfill(3) for c in args.cases.split(",")}
        cases = [c for c in cases if c in want]
    if not args.all:
        cases = cases[: int(args.cases and 99 or 6)]

    for case in cases:
        d = root / case
        labels = sorted(
            f for f in d.iterdir()
            if f.is_file() and ("label" in f.name.lower() or "seg" in f.name.lower())
        )
        for f in labels:
            print("=" * 78)
            print(f"{case} / {f.name}")
            try:
                rows, geo = analyze(f)
                nz, ny, nx, sp = geo
                print(f"  网格 {nz}×{ny}×{nx}  spacing(x,y,z)={sp}")
                print(verdict(rows))
            except Exception as exc:                                # noqa: BLE001
                print(f"  [X] 分析失败: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
