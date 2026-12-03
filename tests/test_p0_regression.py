# -*- coding: utf-8 -*-
"""
P0 回归测试（审查 §三 P0 第 6 条「做针对性回归」）。

覆盖：数字与陌生 ID · 压缩与未压缩输入 · 缺病例 · 多余病例 · 重复病例 ·
      NaN/Inf · 异常几何 · 旧目标文件 · 目标目录覆盖保护。

跑法：
    python tests/test_p0_regression.py

⚠️ NaN/Inf 只能**在内存里**测：本机 SimpleITK 的 NIfTI 编解码会把 NaN/Inf
   **静默换成 0**（`.mha/.nrrd/.tif` 才保留）⇒ 落盘一个"NaN 场"是测不出来的，
   这是 2026-10-13 审查里踩过的坑。所以这里直接单测 `validate_field` 纯函数。
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "02_code"))
from common.caseid import norm_pair_case  # noqa: E402
from submit.make_submission import validate_field  # noqa: E402

PY = sys.executable
SUB = ROOT / "02_code/submit/make_submission.py"
EVAL = ROOT / "02_code/eval/eval_with_fold.py"
CT = ROOT / "01_data/processed/ct"
REAL_FIELDS = ROOT / "06_tmp/ENS5_fields"

PASS, FAIL = 0, 0


def check(name: str, cond: bool, detail: str = ""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [OK] {name}")
    else:
        FAIL += 1
        print(f"  [XX] {name}  {detail}")


def cli(args):
    p = subprocess.run([PY] + [str(a) for a in args], cwd=str(ROOT),
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    return p.returncode, (p.stdout or "") + (p.stderr or "")


# ─────────────────────────────────────────────────────────────
print("\n[1] caseid 归一化（唯一实现，全链路一致）")
check("'17' → pair_017", norm_pair_case("17") == "pair_017")
check("'017' → pair_017", norm_pair_case("017") == "pair_017")
check("'pair_017' 原样", norm_pair_case("pair_017") == "pair_017")
check("'test_01' → pair_test_01（旧代码 int() 必崩）",
      norm_pair_case("test_01") == "pair_test_01")
check("'test_1' → pair_test_1", norm_pair_case("test_1") == "pair_test_1")

# ─────────────────────────────────────────────────────────────
print("\n[2] validate_field 单元（NaN 只能在内存里测）")
ct = sitk.ReadImage(str(CT / "pair_017.nii.gz"))
shape = (ct.GetSize()[2], ct.GetSize()[1], ct.GetSize()[0])

arr = np.zeros(shape + (3,), dtype=np.float32)
good = sitk.GetImageFromArray(arr, isVector=True)
good.CopyInformation(ct)
ok, reason, mx = validate_field(good, ct, 1500.0)
check("正常零场通过", ok and mx == 0.0, f"{ok} {reason}")

arr_nan = arr.copy()
arr_nan[5, 5, 5, 0] = np.nan
nan_img = sitk.GetImageFromArray(arr_nan, isVector=True)
nan_img.CopyInformation(ct)
ok, reason, mx = validate_field(nan_img, ct, 1500.0)
check("NaN 被拒（旧版会因为 `NaN > 阈值` 为 False 而放行）", ok is False, f"{ok} {reason}")
check("NaN 拒绝理由含'非有限值'", "非有限值" in reason, reason)

arr_inf = arr.copy()
arr_inf[1, 1, 1, 2] = np.inf
inf_img = sitk.GetImageFromArray(arr_inf, isVector=True)
inf_img.CopyInformation(ct)
ok, reason, _ = validate_field(inf_img, ct, 1500.0)
check("Inf 被拒", ok is False and "非有限值" in reason, f"{ok} {reason}")

arr_big = arr.copy()
arr_big[0, 0, 0, :] = 4000.0
big_img = sitk.GetImageFromArray(arr_big, isVector=True)
big_img.CopyInformation(ct)
ok, reason, mx = validate_field(big_img, ct, 1500.0)
check("超幅值被拒", ok is False and "幅值" in reason, f"{ok} {reason}")

two = sitk.GetImageFromArray(np.zeros(shape + (2,), dtype=np.float32), isVector=True)
two.CopyInformation(ct)
ok, reason, _ = validate_field(two, ct, 1500.0)
check("分量≠3 被拒", ok is False and "分量" in reason, f"{ok} {reason}")

other = sitk.ReadImage(str(CT / "pair_018.nii.gz"))
ok, reason, _ = validate_field(good, other, 1500.0)
check("几何≠CT 被拒", ok is False and "几何" in reason, f"{ok} {reason}")

# ─────────────────────────────────────────────────────────────
tmp = Path(tempfile.mkdtemp(prefix="p0reg_"))
try:
    print("\n[3] make_submission CLI 负例")
    fl = tmp / "fields"
    shutil.copytree(REAL_FIELDS, fl)

    rc, out = cli([str(SUB), "--fields", str(fl), "--ct", str(CT),
                   "--out", str(tmp / "o1"), "--cases", "017,018"])
    check("缺病例被拒", rc != 0, f"rc={rc}")

    rc, out = cli([str(SUB), "--fields", str(fl), "--ct", str(CT),
                   "--out", str(tmp / "o2"), "--cases", "test_01", "--allow-extra-source"])
    check("陌生 ID 不崩、干净报错（旧版 ValueError）",
          rc != 0 and "Traceback" not in out, f"rc={rc} out={out[-200:]}")

    rc, out = cli([str(SUB), "--fields", str(fl), "--ct", str(CT),
                   "--out", str(tmp / "o3"), "--cases", "017,018,019,020,021,022,023"])
    check("源目录多余场被拒（审查 §三 P0：旧版只查缺不查多）",
          rc != 0 and "之外的场" in out, f"rc={rc} out={out[-200:]}")

    rc, out = cli([str(SUB), "--fields", str(fl), "--ct", str(CT),
                   "--out", str(tmp / "o3b"), "--cases", "017,018,019,020,021,022,023",
                   "--allow-extra-source"])
    check("--allow-extra-source 可放行", rc == 0, f"rc={rc}")

    okdir = tmp / "o4"
    rc, out = cli([str(SUB), "--fields", str(fl), "--ct", str(CT), "--out", str(okdir),
                   "--cases", "017,018,019,020,021,022,023,024"])
    check("正常 8 例通过", rc == 0, f"rc={rc}")

    n_before = len(list(okdir.glob("*.nii.gz")))
    rc, out = cli([str(SUB), "--fields", str(fl), "--ct", str(CT), "--out", str(okdir),
                   "--cases", "017,018,019,020,021,022,023,024"])
    check("旧目标目录默认拒绝覆盖", rc != 0 and "已存在且非空" in out, f"rc={rc}")
    check("被拒后目标目录未被改动",
          len(list(okdir.glob("*.nii.gz"))) == n_before == 8)

    rc, out = cli([str(SUB), "--fields", str(fl), "--ct", str(CT), "--out", str(okdir),
                   "--cases", "017,018,019,020,021,022,023,024", "--force"])
    check("--force 可覆盖且仍为 8 例",
          rc == 0 and len(list(okdir.glob("*.nii.gz"))) == 8, f"rc={rc}")

    # 未压缩 .nii 输入
    fl2 = tmp / "fields_nii"
    fl2.mkdir()
    for p in sorted(fl.glob("*.nii.gz")):
        sitk.WriteImage(sitk.ReadImage(str(p)), str(fl2 / (p.name[:-3])))  # .nii
    rc, out = cli([str(SUB), "--fields", str(fl2), "--ct", str(CT), "--out", str(tmp / "o5"),
                   "--cases", "017,018,019,020,021,022,023,024"])
    check("未压缩 .nii 输入可用", rc == 0, f"rc={rc} {out[-200:]}")

    # 歧义：同名两种后缀同时存在
    fl3 = tmp / "fields_amb"
    shutil.copytree(fl, fl3)
    first = sorted(fl3.glob("*.nii.gz"))[0]
    sitk.WriteImage(sitk.ReadImage(str(first)), str(fl3 / (first.name[:-3])))
    rc, out = cli([str(SUB), "--fields", str(fl3), "--ct", str(CT), "--out", str(tmp / "o6"),
                   "--cases", "017,018,019,020,021,022,023,024"])
    check("同病例多后缀 → 报歧义", rc != 0 and "歧义" in out, f"rc={rc} {out[-200:]}")

    print("\n[4] eval_with_fold CLI 负例")
    W = ROOT / "06_tmp/ENS5_work"
    base = ["--field", f"{W}/FA_ens:021,022,023,024", "--field", f"{W}/FB_ens:017,018,019,020"]

    rc, out = cli([str(EVAL)] + base + ["--name", "ok"])
    check("正常 8 例基线退出码 0", rc == 0, f"rc={rc}")

    rc, out = cli([str(EVAL), "--field", f"{W}/FA_ens:021,022,023,024",
                   "--field", f"{W}/FA_ens:021,022,023,024", "--name", "dup"])
    check("重复病例 → 非零(2)", rc == 2 and "重复" in out, f"rc={rc}")

    rc, out = cli([str(EVAL)] + base + ["--name", "miss", "--expect-cases", "017,018,019,020"])
    check("--expect-cases 集合不符 → 非零(2)", rc == 2 and "不匹配" in out, f"rc={rc}")

    rc, out = cli([str(EVAL)] + base + ["--name", "exact",
                   "--expect-cases", "017,018,019,020,021,022,023,024"])
    check("--expect-cases 精确匹配 → 0", rc == 0, f"rc={rc}")

    import importlib
    ewf = importlib.import_module("eval.eval_with_fold")
    got = ewf.parse_spec("some/dir:test_01,test_02")[1]
    check("非数字病例表可解析（旧正则只认数字）",
          got == ["test_01", "test_02"], f"got={got}")
    got2 = ewf.parse_spec("G:/a/b/fields")[1]
    check("Windows 盘符路径不被误当病例表", got2 is None, f"got={got2}")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print(f"\n{'='*60}\n通过 {PASS} / 失败 {FAIL}")
sys.exit(1 if FAIL else 0)
