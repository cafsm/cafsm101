# -*- coding: utf-8 -*-
"""
生成提交文件：把某个方法产出的形变场规范化到 05_submit/predictions/。

契约（02_code/README.md 第 7 节）：**提交文件只由 code/submit 生成，不手工拼**。

⚠️ 官方提交格式（文件名、是否打包、坐标系/单位约定）**尚未发布**
   （见 04_report/00_赛前简报与行动计划.md 的"待确认"）。
   本脚本按以下**合理默认**执行，官方说明出来后按需调整：
     - 目录    05_submit/predictions/
     - 文件名  pair_{case}.nii.gz
     - 内容    3 分量形变场，几何与 CT 完全一致，位移单位 = 物理 mm（R-002）

校验（**事务式**：全部通过才写盘，任一失败则整体拒绝）
----------------------------------------------------
     1) 分量数 = 3
     2) 非有限值（NaN/Inf）一律拒绝（2026-10-13 修：旧版 maxd 为 NaN 时
        `maxd > threshold` 为 False，会把坏场当成合格复制出去，返回 0）
     3) 几何与对应 CT 完全一致（size/spacing/origin/direction）
     4) 位移幅值在合理范围（防止把错单位的场交上去）
     5) 期望病例集合**精确匹配**：声明了几例就必须产出几例，缺一即失败
     6) **源目录多余场**默认拒绝（2026-10-16 修，审查 §三 P0：
        旧版只查"缺"，不查"多"，会把不属于本轮的场悄悄带进提交）
     7) **写盘后逐文件回读复验**（分量/几何/有限性/SHA256），
        复验通过才把 staging **整体切换**成目标目录
        （旧版是逐文件 move 进一个可能已有旧文件的目标目录，
         中途中断会留下新旧混合的提交）

2026-10-16 P0 修复（审查 §三）：
     - `norm_case` 原来写死 `int(c)`，遇到 `test_01` 这类**非数字 ID 直接 ValueError**
       ⇒ 改用 `common/caseid.py` 的**唯一**归一化实现（全链路一个答案）。
     - 支持 `.nii.gz` 与 `.nii` 两种后缀；同一病例匹配到多个文件时**报歧义**，
       不按遍历顺序覆盖。
     - 目标目录已有内容时**默认拒绝**，需显式 `--force` 才覆盖。

用法
----
    python 02_code/submit/make_submission.py \
        --fields 06_tmp/bspline_fields \
        --ct     01_data/processed/ct \
        --out    05_submit/predictions \
        --cases  017,018,019,020,021,022,023,024 \
        --source-ckpt 06_tmp/FINAL/best.pt \
        --preproc-version aligned_v1/imageonly_v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "02_code"))
from common.caseid import norm_pair_case  # noqa: E402

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

GEOM_TOL = 1e-4
FIELD_EXTS = (".nii.gz", ".nii")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def geometry(img: sitk.Image) -> tuple:
    return (
        tuple(img.GetSize()),
        tuple(round(v, 6) for v in img.GetSpacing()),
        tuple(round(v, 6) for v in img.GetOrigin()),
        tuple(round(v, 6) for v in img.GetDirection()),
    )


def norm_case(c: str) -> str:
    """统一的病例名归一化（**唯一实现**在 common/caseid.py）。"""
    return norm_pair_case(c)


def strip_ext(name: str) -> str:
    for e in FIELD_EXTS:
        if name.endswith(e):
            return name[: -len(e)]
    return name


def scan_fields(fields_dir: Path) -> dict[str, list[Path]]:
    """扫出目录里所有形变场 → {归一化病例名: [文件…]}（同名的两种后缀会落到同一篮子）。"""
    found: dict[str, list[Path]] = {}
    items = sorted(fields_dir.iterdir()) if fields_dir.is_dir() else []
    for p in items:
        if p.is_file() and p.name.endswith(FIELD_EXTS):
            found.setdefault(strip_ext(p.name), []).append(p)
    return found


def resolve_field(fields_dir: Path, case: str, scanned=None) -> Path | None:
    """
    找到病例对应的形变场文件。优先精确名，其次裸编号（去掉 `pair_` 前缀）。
    同一病例匹配到**多个**文件时抛 ValueError（歧义必须报错，不能按遍历顺序覆盖）。
    """
    cands: list[Path] = []
    bare = case[len("pair_"):] if case.startswith("pair_") else case
    for stem in dict.fromkeys([case, bare]):
        for ext in FIELD_EXTS:
            p = fields_dir / f"{stem}{ext}"
            if p.exists() and p not in cands:
                cands.append(p)
    if not cands and scanned is not None:
        cands = list(scanned.get(case, [])) + list(scanned.get(bare, []))
        cands = list(dict.fromkeys(cands))
    if not cands:
        return None
    if len(cands) > 1:
        raise ValueError(f"{case} 在 {fields_dir} 匹配到多个文件：{[c.name for c in cands]}")
    return cands[0]


def validate_field(img: sitk.Image, ct: sitk.Image, max_disp: float):
    """
    单个形变场的全部校验（**纯函数，便于回归测试**）。

    返回 (ok, reason, maxd)。顺序很重要：**先查非有限值**，因为
    `np.linalg.norm(...).max()` 遇到 NaN 会变成 NaN，而 `NaN > 阈值` 为 False
    —— 旧版据此误判为"合格"并把坏场复制出去（审查 §9.1）。
    """
    ncomp = img.GetNumberOfComponentsPerPixel()
    if ncomp != 3:
        return False, f"分量={ncomp}", None
    if geometry(img) != geometry(ct):
        return False, "几何≠CT", None
    arr = sitk.GetArrayFromImage(img).astype(np.float64)
    if not np.isfinite(arr).all():
        n_nf = int((~np.isfinite(arr)).sum())
        return False, f"非有限值x{n_nf}", None
    maxd = float(np.linalg.norm(arr, axis=-1).max())
    if maxd > max_disp:
        return False, f"幅值{maxd:.0f}mm", maxd
    return True, "", maxd


def find_ct(ct_dir: Path, case: str) -> Path | None:
    for ext in FIELD_EXTS:
        stem = case if case.startswith("pair_") else f"pair_{case}"
        for cand in (ct_dir / f"{stem}{ext}", ct_dir / f"{case}{ext}"):
            if cand.exists():
                return cand
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fields", required=True, help="形变场目录")
    ap.add_argument("--ct", required=True, help="CT 目录（几何基准）")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--cases", default=None,
                    help="逗号分隔的期望病例集合；给定则必须**精确匹配**，缺一即失败")
    ap.add_argument("--expect-cases", default=None,
                    help="同 --cases，用于「必须精确等于」的正式提交；两者等价，仅语义更明确")
    ap.add_argument("--allow-extra-source", action="store_true",
                    help="允许源目录存在期望集合之外的场（默认拒绝，审查 §三 P0）")
    ap.add_argument("--force", action="store_true",
                    help="目标目录已存在且非空时允许覆盖（默认拒绝）")
    ap.add_argument("--skip-readback", action="store_true",
                    help=argparse.SUPPRESS)
    ap.add_argument("--max-disp", type=float, default=1500.0,
                    help="允许的最大位移幅值(mm)，超出视为异常（默认 1500："
                         "全局刚性场在体数据角落处可达 ~780mm，800 会误杀）")
    ap.add_argument("--warn-disp", type=float, default=800.0,
                    help="超过该幅值只告警不拒绝")
    ap.add_argument("--source-ckpt", default=None, help="产场用的 checkpoint（写进 manifest）")
    ap.add_argument("--preproc-version", default=None, help="预处理/缓存版本（写进 manifest）")
    ap.add_argument("--manifest", default=None, help="manifest 输出路径（默认 <out>/../manifest.json）")
    args = ap.parse_args()

    fields_dir = Path(args.fields)
    ct_dir = Path(args.ct)
    out_dir = Path(args.out)
    manifest_path = Path(args.manifest) if args.manifest else out_dir.parent / "manifest.json"

    cases_arg = args.expect_cases or args.cases
    scanned = scan_fields(fields_dir)

    # ---- 期望病例集合 ----------------------------------------------------
    if cases_arg:
        want = [norm_case(c) for c in cases_arg.split(",") if c.strip()]
    else:
        want = sorted(scanned.keys())
    want = list(dict.fromkeys(want))                 # 去重保序
    if not want:
        print(f"[X] {fields_dir} 下没有任何形变场（{'/'.join(FIELD_EXTS)}）—— 无可提交内容")
        return 1

    # ---- 源目录多余场：默认拒绝（审查 §三 P0）-----------------------------
    # 只对"扫到的标准命名"做比对；非 .nii/.nii.gz 的杂项文件不参与（例如 README）。
    extra = sorted(set(scanned.keys()) - set(want))
    if extra and not args.allow_extra_source:
        print(f"[X] 源目录 {fields_dir} 有期望集合之外的场：{extra}")
        print("    —— 默认拒绝（避免把不属于本轮的场带进提交）；确需放行请加 --allow-extra-source")
        return 1
    elif extra:
        print(f"[!] 源目录有多余场（已放行）：{extra}")

    # ---- 目标目录：默认拒绝覆盖 -------------------------------------------
    if out_dir.exists() and any(out_dir.iterdir()) and not args.force:
        print(f"[X] 目标目录 {out_dir} 已存在且非空 —— 默认拒绝覆盖（加 --force 才允许）")
        return 1

    print(f"生成提交 | 期望 {len(want)} 例 | {fields_dir} -> {out_dir}")
    print("-" * 74)

    # ---- 阶段 A：只校验，不写任何目标文件 --------------------------------
    checked: list[tuple[str, Path, float]] = []      # (name, src, maxd)
    bad: list[str] = []
    for case in want:
        name = case if case.startswith("pair_") else f"pair_{case}"
        try:
            src = resolve_field(fields_dir, name, scanned)
        except ValueError as e:
            bad.append(f"{name}(歧义:{e})"); print(f"  [X] {e}"); continue
        if src is None:
            bad.append(f"{name}(缺文件)"); print(f"  [X] {name} 找不到形变场文件"); continue

        ct_path = find_ct(ct_dir, name)
        if ct_path is None:
            bad.append(f"{name}(无对应CT)"); print(f"  [X] {name} 找不到对应 CT"); continue
        ct = sitk.ReadImage(str(ct_path))

        img = sitk.ReadImage(str(src))
        ok, reason, maxd = validate_field(img, ct, args.max_disp)
        if not ok:
            bad.append(f"{name}({reason})")
            print(f"  [X] {name} {reason} —— 拒绝")
            if reason == "几何≠CT":
                print(f"      field size={img.GetSize()} spacing={img.GetSpacing()}")
                print(f"      CT    size={ct.GetSize()} spacing={ct.GetSpacing()}")
            continue
        if maxd > args.warn_disp:
            print(f"  [!] {name} 位移幅值 {maxd:.0f}mm 偏大（>{args.warn_disp:.0f}mm）"
                  f"，已放行但请确认这是全局刚性场在角落处的正常尾巴")
        checked.append((name, src, maxd))

    if bad:
        print("-" * 74)
        print(f"[X] {len(bad)} 例未通过校验：{bad}")
        print("    —— 整体拒绝，未写入任何文件（避免新旧混合的提交目录）")
        return 1

    # ---- 阶段 B：写入 staging → 回读复验 → 整体切换 ------------------------
    token = f"{int(time.time())}_{out_dir.name}"
    staging = out_dir.parent / f".{out_dir.name}_staging_{token}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

    entries = []
    for name, src, maxd in checked:
        dst = staging / f"{name}.nii.gz"
        shutil.copyfile(src, dst)
        entries.append({"case": name, "file": f"{name}.nii.gz",
                        "max_disp_mm": round(maxd, 3),
                        "sha256": sha256_file(dst),
                        "source": str(src)})

    # ---- 回读复验：写进 staging 的每一个文件都要再读一遍并对上 ----
    if not args.skip_readback:
        rb_bad = []
        for e in entries:
            p = staging / e["file"]
            if sha256_file(p) != e["sha256"]:
                rb_bad.append(f"{e['case']}(SHA256)")
                continue
            img = sitk.ReadImage(str(p))
            ct = sitk.ReadImage(str(find_ct(ct_dir, e["case"])))
            ok, reason, _ = validate_field(img, ct, args.max_disp)
            if not ok:
                rb_bad.append(f"{e['case']}({reason})")
        if rb_bad:
            shutil.rmtree(staging, ignore_errors=True)
            print("-" * 74)
            print(f"[X] 回读复验失败：{rb_bad} —— 已清理 staging，未改动目标目录")
            return 1

    # ---- 整体切换（先挪走旧目录，成功后才删）------------------------------
    old_backup = None
    if out_dir.exists():
        old_backup = out_dir.parent / f".{out_dir.name}_old_{token}"
        out_dir.rename(old_backup)
    try:
        staging.rename(out_dir)
    except Exception as e:                                  # noqa: BLE001
        if old_backup is not None and not out_dir.exists():
            old_backup.rename(out_dir)                      # 回滚，旧版本继续可用
        shutil.rmtree(staging, ignore_errors=True)
        print(f"[X] 切换目标目录失败：{e} —— 已回滚，旧版本保持可用")
        return 1
    if old_backup is not None:
        shutil.rmtree(old_backup, ignore_errors=True)

    manifest = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "fields_dir": str(fields_dir),
        "ct_dir": str(ct_dir),
        "out_dir": str(out_dir),
        "n_cases": len(entries),
        "source_ckpt": args.source_ckpt,
        "preproc_version": args.preproc_version,
        "max_disp_threshold_mm": args.max_disp,
        "cases": entries,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1),
                             encoding="utf-8")

    for e in entries:
        print(f"  [OK] {e['case']}  位移max={e['max_disp_mm']:.1f}mm  -> {e['file']}")
    print("-" * 74)
    print(f"完成 {len(entries)}/{len(want)} 例 → {out_dir}")
    print(f"manifest → {manifest_path}")
    return 0 if len(entries) == len(want) and entries else 1


if __name__ == "__main__":
    raise SystemExit(main())
