# -*- coding: utf-8 -*-
"""
把各配置的折外结果汇总成实验矩阵表（交接文档建议的
`04_report/15_experiment_matrix.csv`）。

输入：`06_tmp/experiments/<配置>_OOF.csv`（由 evaluate_oof.py 产出）
      + 可选的额外 OOF（B0、现有模型诊断）。
用法：
    python 02_code/eval/summarize_matrix.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# 配置说明（架构 / 相似度 / 器官Dice / int_steps）
DESC = {
    "B0": ("无（纯全局对齐）", "—", "否", 0),
    "B1": ("官方 VxmDense", "NCC", "否", 0),
    "B2": ("官方 VxmDense", "NCC", "是", 0),
    "B3": ("官方 VxmDense", "NCC+MIND", "是", 0),
    "B4": ("官方+flow尺度适配", "NCC+MIND", "是", 0),
    "B5": ("官方+flow尺度适配", "MIND", "是", 0),
    "C0": ("本项目自实现", "NCC+MIND", "是", 0),
    "C1": ("本项目自实现", "MIND", "是", 0),
    "B4L": ("官方+flow尺度适配(350轮)", "NCC+MIND", "是", 0),
    "B3L": ("官方默认初始化(350轮)", "NCC+MIND", "是", 0),
    "C0L": ("本项目自实现(350轮)", "NCC+MIND", "是", 0),
}
EXTRA_OOF = {
    "B0": ROOT / "06_tmp" / "experiments" / "B0_global" / "eval.csv",
    "legacy_foldmodels": ROOT / "06_tmp" / "_diag_new" / "OOF_legacy_models.csv",
}


def read_oof(path: Path):
    rows = {}
    for r in csv.DictReader(path.open(encoding="utf-8-sig")):
        c = r.get("case", "")
        if c.startswith("pair_"):
            rows[c] = float(r["dsc"]) if r.get("dsc") else None
        elif c == "DSC_mean":
            rows["_mean"] = float(r["dsc"])
        elif c.startswith("DSC30_bottom"):
            rows["_dsc30"] = float(r["dsc"])
            rows["_k"] = int(c.split("bottom")[1])
    return rows


def main() -> int:
    cases = [f"pair_{i:03d}" for i in range(17, 25)]
    table = []
    sources = {}
    for cfg in DESC:
        p = ROOT / "06_tmp" / "experiments" / f"{cfg}_OOF.csv"
        if p.exists():
            sources[cfg] = p
    sources.update({k: v for k, v in EXTRA_OOF.items() if v.exists()})

    for name, path in sources.items():
        d = read_oof(path)
        arch, sim, dice, ist = DESC.get(name, ("—", "—", "—", "—"))
        row = {"配置": name, "架构": arch, "相似度": sim, "器官Dice": dice,
               "int_steps": ist}
        for c in cases:
            row[c] = "" if d.get(c) is None else round(d[c], 4)
        row["DSC_mean"] = round(d.get("_mean", float("nan")), 4)
        row["DSC30"] = round(d.get("_dsc30", float("nan")), 4)
        table.append(row)

    out = ROOT / "04_report" / "15_experiment_matrix.csv"
    cols = ["配置", "架构", "相似度", "器官Dice", "int_steps"] + cases + \
           ["DSC_mean", "DSC30"]
    with out.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in table:
            w.writerow(r)
    print(f"→ {out}")
    print(f"{'配置':<20}{'架构':<16}{'DSC_mean':>10}{'DSC30':>9}")
    for r in table:
        print(f"{r['配置']:<20}{r['架构']:<16}{r['DSC_mean']:>10}{r['DSC30']:>9}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
