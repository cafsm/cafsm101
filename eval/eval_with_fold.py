# -*- coding: utf-8 -*-
"""
统一评测：**同时**报 DSC/DSC30（dsc_eval 口径）与形变折叠比例（审查 §4 要求，
"每个新方案同时报告原CT网格DSC/DSC30、器官/身体内折叠比例"）。

用法
----
    python 02_code/eval/eval_with_fold.py \
        --field 06_tmp/experiments2/I5_foldA_s42/fields:021,022,023,024 \
        --field 06_tmp/experiments2/I5_foldB_s42/fields:017,018,019,020 \
        --name I5 --out 06_tmp/experiments2/I5_eval_fold.csv

（`--field DIR:CASES` 的解析规则与 evaluate_oof.py 一致：按**最后一个**冒号切，
  避免 Windows 盘符被误当分隔符。）

2026-10-16 P0 修复（审查 §三「评测与打包的完整性保证不充分」）
------------------------------------------------------------
旧版的问题：`ok = [r for r in rows if r.get("dsc") is not None]` 会**静默丢掉**
DSC 未定义的病例，然后只在幸存者上算均值，且**永远返回 0**。
⇒ 一个"8 例里 3 例算不出来"的运行会被当成成功，分数还偏高。

现在的保证（**不改变任何有效输入的计算结果**，只加闸门）：
    1) **重复病例**（跨 --field 或同一 --field 内）→ 直接失败
    2) **DSC 未定义**（双方都空等）→ 列为失败并回非零
    3) `--expect-cases` 给定时期望集合必须**精确匹配**（缺/多都失败）
    4) 任一失败 ⇒ 返回非零退出码
    5) 病例表不再要求是纯数字（`test_01` 这类新 ID 也能写）

⚠️ 已知遗留（审查亦指出，本轮未改）：身体区域仍以 `CT ≥ 40 HU` 近似，
    不是真正的身体掩膜，统计口径需在正式评测口径公布后同步。
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "02_code"))
from common.caseid import norm_pair_case  # noqa: E402
from eval.dsc_eval import dsc30, evaluate_case  # noqa: E402

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# 病例表令牌：字母/数字/下划线/点/连字符（原来只认纯数字，见模块 docstring 第 5 条）
_CASE_RE = re.compile(r"^\s*[\w.\-]+\s*(,\s*[\w.\-]+\s*)*$")


def parse_spec(spec: str):
    if ":" in spec:
        d, cs = spec.rsplit(":", 1)
        if _CASE_RE.match(cs):
            return Path(d), [c.strip() for c in cs.split(",") if c.strip()]
    return Path(spec), None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--field", action="append", required=True,
                    help="可重复：<形变场目录>:<病例表>")
    ap.add_argument("--name", default="run")
    ap.add_argument("--expect-cases", default=None,
                    help="逗号分隔：给定则病例集合必须精确匹配（缺/多都失败）")
    ap.add_argument("--ct", default=str(ROOT / "01_data/processed/ct"))
    ap.add_argument("--ct-label", default=str(ROOT / "01_data/processed/ct_label"))
    ap.add_argument("--mr-label", default=str(ROOT / "01_data/processed/mr_label"))
    ap.add_argument("--aligned", default=str(ROOT / "01_data/aligned_v1"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ct_dir, ctl_dir, mrl_dir = Path(args.ct), Path(args.ct_label), Path(args.mr_label)
    al = Path(args.aligned)

    # ---- 展开 (目录, 病例) 列表，并查重复 --------------------------------
    jobs: list[tuple[Path, str]] = []
    for spec in args.field:
        d, cases = parse_spec(spec)
        if cases is None:
            cases = sorted(p.name[:-len(".nii.gz")] for p in d.glob("*.nii.gz"))
        for c in cases:
            jobs.append((d, norm_pair_case(c)))

    seen: dict[str, int] = {}
    dups: list[str] = []
    for _d, c in jobs:
        seen[c] = seen.get(c, 0) + 1
    dups = sorted(k for k, v in seen.items() if v > 1)
    if dups:
        print(f"[X] 病例重复出现（同一例被算了多次）：{dups} —— 拒绝评测")
        return 2

    if args.expect_cases:
        want = sorted({norm_pair_case(c) for c in args.expect_cases.split(",") if c.strip()})
        got = sorted(seen.keys())
        miss = sorted(set(want) - set(got))
        extra = sorted(set(got) - set(want))
        if miss or extra:
            print(f"[X] 病例集合不匹配：缺 {miss} 多 {extra}（期望 {len(want)} 例，实际 {len(got)} 例）")
            return 2

    rows = []
    failed: list[str] = []
    for d, c in jobs:
        try:
            r = evaluate_case(c, d, ct_dir, ctl_dir, mrl_dir, "mean")
            ct_img = sitk.ReadImage(str(al / "ct" / f"{c}.nii.gz"))
            lab = sitk.GetArrayFromImage(sitk.ReadImage(str(al / "ct_label" / f"{c}.nii.gz")))
            body = sitk.GetArrayFromImage(sitk.BinaryThreshold(ct_img, 40, 1e9)) > 0
            fld = sitk.ReadImage(str(d / f"{c}.nii.gz"))
            arr = sitk.GetArrayFromImage(fld).astype(np.float64)
            if not np.isfinite(arr).all():
                raise ValueError(f"形变场含非有限值 x{int((~np.isfinite(arr)).sum())}")
            det = sitk.GetArrayFromImage(sitk.DisplacementFieldJacobianDeterminant(
                sitk.Cast(fld, sitk.sitkVectorFloat64), useImageSpacing=True))
            organ = lab > 0
            r.update(fold_organ=float((det[organ] <= 0).mean()),
                     fold_body=float((det[body] <= 0).mean()),
                     det_min_organ=float(det[organ].min()))
        except Exception as e:                                  # noqa: BLE001
            print(f"[X] {c} 评测失败：{type(e).__name__}: {e}")
            failed.append(c)
            continue
        if r.get("dsc") is None:
            print(f"[X] {c} DSC 未定义（双方都空？）—— 计为失败")
            failed.append(c)
            continue
        rows.append(r)

    if failed:
        print(f"[X] {len(failed)} 例未得到有效分数：{failed} —— 拒绝出分（返回非零）")
        return 3

    ok = rows
    scores = [r["dsc"] for r in ok]
    mean_dsc = float(np.mean(scores))
    d30, k = dsc30(scores)
    fo = float(np.mean([r["fold_organ"] for r in ok]))
    fb = float(np.mean([r["fold_body"] for r in ok]))
    print(f"[{args.name}] N={len(scores)} DSC={mean_dsc:.4f} DSC30={d30:.4f} | "
          f"折叠 器官内{fo*100:.1f}% 身体内{fb*100:.1f}%")
    for r in sorted(rows, key=lambda x: x["case"]):
        print(f"   {r['case']} dsc={r['dsc']:.4f} fold_organ={r['fold_organ']*100:.1f}% "
              f"det_min={r['det_min_organ']:.1f}")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=["case", "dsc", "dsc_liver", "dsc_spleen",
                                               "dsc_kidney", "n_organs", "fold_organ",
                                               "fold_body", "det_min_organ"],
                               extrasaction="ignore")
            w.writeheader()
            for r in sorted(rows, key=lambda x: x["case"]):
                w.writerow(r)
            w.writerow({})
            w.writerow({"case": "DSC_mean", "dsc": round(mean_dsc, 6),
                        "fold_organ": round(fo, 6), "fold_body": round(fb, 6)})
            w.writerow({"case": f"DSC30_bottom{k}", "dsc": round(d30, 6)})
        print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
