# -*- coding: utf-8 -*-
"""
折外（out-of-fold）结果聚合器。

**不另造 Dice 定义**：直接复用 `dsc_eval.evaluate_case` 与 `dsc_eval.dsc30`。
同时严格按交接文档第 10 节的要求：

    「每次输出 8 例折外预测…合并 8 例分数后计算 DSC30，
      **不能直接平均两个 4 例折的 DSC30**。」

用法
----
    python 02_code/eval/evaluate_oof.py \
        --fold "06_tmp/exp1/fields:021,022,023,024" \
        --fold "06_tmp/exp1/fields2:017,018,019,020" \
        --ct 01_data/processed/ct --ct-label 01_data/processed/ct_label \
        --mr-label 01_data/processed/mr_label --out 06_tmp/exp1/oof.csv
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.caseid import norm_pair_case  # noqa: E402
from eval.dsc_eval import dsc30, evaluate_case  # noqa: E402

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

_CASE_RE = re.compile(r"^\s*\d+\s*(,\s*\d+\s*)*$")


def parse_fold(spec: str):
    """
    'dir:017,018' → (Path(dir), [case, ...])；不带病例表时取目录下全部。

    ⚠️ 2026-10-13 修（审查 §9.3）：旧版用 `spec.split(":", 1)` 取第一个冒号，
    Windows 绝对路径 `G:\\algo_contest\\x:017,018` 会被拆成 `G` 与
    `\\algo_contest\\x:017,018`。改为**按最后一个冒号**切，且只有当冒号右侧
    确实是"数字逗号表"时才当作病例表，否则整串都算路径。
    """
    if ":" in spec:
        d, cs = spec.rsplit(":", 1)
        if _CASE_RE.match(cs):
            return Path(d), [c.strip() for c in cs.split(",") if c.strip()]
    return Path(spec), None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", action="append", default=None,
                    help="可重复：<形变场目录>:<病例逗号表>")
    ap.add_argument("--fold-dir", action="append", default=None,
                    help="可重复：形变场目录（与 --fold-cases 一一对应，路径含冒号时用这个）")
    ap.add_argument("--fold-cases", action="append", default=None,
                    help="可重复：与 --fold-dir 一一对应的病例逗号表")
    ap.add_argument("--ct", required=True)
    ap.add_argument("--ct-label", required=True)
    ap.add_argument("--mr-label", required=True)
    ap.add_argument("--agg", default="mean", choices=["mean", "median", "min"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    specs = list(args.fold or [])
    if args.fold_dir:
        if args.fold_cases and len(args.fold_cases) != len(args.fold_dir):
            print("[X] --fold-dir 与 --fold-cases 数量不一致")
            return 2
        for i, d in enumerate(args.fold_dir):
            cs = args.fold_cases[i] if args.fold_cases else ""
            specs.append(f"{d}:{cs}" if cs else d)
    if not specs:
        print("[X] 需要至少一个 --fold 或 --fold-dir")
        return 2

    ct_dir, ctl_dir, mrl_dir = Path(args.ct), Path(args.ct_label), Path(args.mr_label)

    rows, seen = [], {}
    for spec in specs:
        pred_dir, cases = parse_fold(spec)
        if cases is None:
            cases = sorted(p.name[:-len(".nii.gz")] for p in pred_dir.glob("*.nii.gz"))
        for c in cases:
            c = norm_pair_case(c)
            if c in seen:
                raise ValueError(f"病例 {c} 出现在多个折中（折外必须互斥）")
            seen[c] = pred_dir
            r = evaluate_case(c, pred_dir, ct_dir, ctl_dir, mrl_dir, args.agg)
            rows.append(r)

    ok = [r for r in rows if r.get("dsc") is not None]
    scores = [r["dsc"] for r in ok]
    print("-" * 68)
    print(f"折外病例 {len(scores)} / {len(rows)} 例评测成功")
    if len(scores) < len(rows):
        failed = [r["case"] for r in rows if r.get("dsc") is None]
        print(f"[!] 失败病例（必须显式报告，不得以成功子集冒充完整成绩）：{failed}")
    if not scores:
        print("[X] 无成功病例")
        return 1

    mean_dsc = float(np.mean(scores))
    d30, k = dsc30(scores)
    print(f"DSC   (均值)   : {mean_dsc:.4f}")
    print(f"DSC30 (最差{k}例): {d30:.4f}   ← 合并 {len(scores)} 例后取 ceil(30%*N)")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        cols = ["case", "dsc", "dsc_liver", "dsc_spleen", "dsc_kidney", "n_organs"]
        with out.open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in sorted(rows, key=lambda x: x["case"]):
                w.writerow(r)
            w.writerow({})
            w.writerow({"case": "DSC_mean", "dsc": round(mean_dsc, 6)})
            w.writerow({"case": f"DSC30_bottom{k}", "dsc": round(d30, 6)})
        print(f"报告已写出     : {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
