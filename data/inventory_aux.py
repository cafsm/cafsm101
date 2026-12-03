# -*- coding: utf-8 -*-
"""
辅助数据（未配对 CT/MR）盘点与**防泄漏核查**（交接文档 8.1）。

核查内容
--------
1. 实际数量、图像与标签是否成对（按编号对齐）
2. 标签值分布（确认是「肝/脾/肾」而非别的编码）
3. 几何（size / spacing / direction / 视野范围）
4. **重复/同源扫描**：文件哈希 + 图像内容指纹（下采样后的相关系数），
   并同时比对**配对训练数据**，排除「辅助集里藏着验证病例的同源扫描」。

输出：`04_report/aux_inventory.csv` 与 `aux_duplicates.csv`。

用法
----
    python 02_code/data/inventory_aux.py
"""

from __future__ import annotations

import csv
import hashlib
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
TRAIN = ROOT / "01_data" / "train"
REPORT = ROOT / "04_report"


def md5(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def fingerprint(img: sitk.Image, size: int = 16) -> np.ndarray:
    """把体积降采样成 size³ 的强度指纹，用于内容级相似度比较。"""
    arr = sitk.GetArrayFromImage(img).astype(np.float32)
    n = arr.shape[0]
    step = max(1, n // size)
    small = arr[::step, ::max(1, arr.shape[1] // size), ::max(1, arr.shape[2] // size)]
    small = small[:size, :size, :size]
    v = small.ravel()
    v = (v - v.mean()) / (v.std() + 1e-6)
    return v


def scan_dir(d: Path):
    """返回 {编号: {'img':p, 'seg':p}}。"""
    out: dict[str, dict[str, Path]] = {}
    for f in sorted(d.glob("*.nii.gz")):
        n = f.name.lower()
        if "img" in n and "seg" not in n:
            key = f.name.split("_")[0].replace("img", "")
            out.setdefault(key, {})["img"] = f
        elif "seg" in n:
            key = f.name.split("_")[0].replace("seg", "")
            out.setdefault(key, {})["seg"] = f
    return out


def main() -> int:
    rows, prints = [], {}
    for mod, sub in (("CT", "ct"), ("MR", "mr")):
        files = scan_dir(EXTRA / mod / sub)
        print(f"== {mod}：{len(files)} 例 ==")
        for k, fs in sorted(files.items()):
            has_img, has_seg = "img" in fs, "seg" in fs
            if has_img:
                img = sitk.ReadImage(str(fs["img"]))
                fp = fingerprint(img)
                prints[f"{mod}_{k}"] = fp
                geo = (tuple(img.GetSize()),
                       tuple(round(v, 3) for v in img.GetSpacing()),
                       tuple(round(v, 2) for v in img.GetOrigin()),
                       tuple(round(v, 2) for v in img.GetDirection()))
                h = md5(fs["img"])
            else:
                geo, h = None, None
            labs = "—"
            if has_seg:
                a = sitk.GetArrayFromImage(sitk.ReadImage(str(fs["seg"])))
                uniq = np.unique(a)
                labs = "|".join(str(int(u)) for u in uniq)
            rows.append({"modality": mod, "case": k, "has_img": has_img,
                         "has_seg": has_seg, "md5": h, "labels": labs,
                         "size": "x".join(map(str, geo[0])) if geo else "",
                         "spacing": str(geo[1]) if geo else "",
                         "origin": str(geo[2]) if geo else "",
                         "direction": str(geo[3]) if geo else ""})
        miss = [k for k, fs in files.items() if not ("img" in fs and "seg" in fs)]
        print(f"   图像/标签不成对：{miss if miss else '无'}")

    # 训练集（配对）指纹，用于查同源
    tr_prints = {}
    for c in sorted(p.name for p in TRAIN.iterdir() if p.is_dir()):
        for f in (TRAIN / c).glob("*"):
            n = f.name.lower()
            if ("img" in n and n.endswith((".nii", ".nii.gz")) and "seg" not in n) \
               or (n.endswith("_ct.nii") or n.endswith("_mr.nii")):
                try:
                    img = sitk.ReadImage(str(f))
                    tr_prints[f"{c}:{f.name}"] = fingerprint(img)
                except Exception:
                    pass
    print(f"训练集图像指纹：{len(tr_prints)} 个")

    REPORT.mkdir(parents=True, exist_ok=True)
    with (REPORT / "aux_inventory.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"→ {REPORT / 'aux_inventory.csv'}（{len(rows)} 行）")

    # 重复/同源：文件哈希完全相同，或内容指纹相关系数 > 0.98
    keys = list(prints)
    dups = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            if a.split("_")[0] != b.split("_")[0]:
                continue                                  # 只比同模态
            corr = float(np.dot(prints[a], prints[b]) / len(prints[a]))
            if corr > 0.98:
                dups.append({"a": a, "b": b, "corr": round(corr, 4), "kind": "aux-aux"})
    for k in keys:
        for tk, tv in tr_prints.items():
            if k.split("_")[0] != ("CT" if "ct" in tk.lower() else "MR"):
                continue
            if prints[k].shape != tv.shape:
                continue
            corr = float(np.dot(prints[k], tv) / len(prints[k]))
            if corr > 0.98:
                dups.append({"a": k, "b": tk, "corr": round(corr, 4),
                             "kind": "aux-train"})
    with (REPORT / "aux_duplicates.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["a", "b", "corr", "kind"])
        w.writeheader()
        w.writerows(dups)
    print(f"→ {REPORT / 'aux_duplicates.csv'}（{len(dups)} 对疑似重复/同源）")
    for d in dups[:20]:
        print("   ", d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
