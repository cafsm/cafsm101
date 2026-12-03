# -*- coding: utf-8 -*-
"""
评测脚本自测 —— 用合成数据验证「形变场方向约定」是否被正确实现。

这是全组最重要的一次自检：
    如果本脚本全 PASS，说明 dsc_eval.py 的方向和口径是对的；
    如果 FAIL，说明形变场方向搞反了，打榜前必须修好。

运行：python 03_代码/eval/selftest.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

# Windows 控制台默认 GBK，强制 UTF-8 输出，避免中文/符号乱码或报错
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dsc_eval import dsc30, dice, warp_mr_label_to_ct  # noqa: E402

PASS, FAIL = "  [PASS]", "  [FAIL]"
_results: list[bool] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    _results.append(bool(cond))
    mark = PASS if cond else FAIL
    print(f"{mark} {name}" + (f"   {detail}" if detail else ""))


# --------------------------------------------------------------------------
def make_synthetic(shift_x: int = 6):
    """
    构造一个合成场景：
        CT 标签：两个方块（1=肝 大块，2=脾 小块）
        MR 标签 = CT 标签沿 x 方向平移 shift_x 个体素
    若 CT 体素 p 对应 MR 位置 p + shift_x，则正确的形变场 = 常数 (+shift_x, 0, 0)。
    """
    size_xyz = (64, 64, 64)
    arr = np.zeros(size_xyz[::-1], dtype=np.int32)      # (z, y, x)

    arr[20:44, 20:44, 20:44] = 1                        # 肝：24^3 方块
    arr[30:36, 10:16, 10:16] = 2                        # 脾：6^3 小方块

    ct_img = sitk.GetImageFromArray(arr)
    ct_img.SetSpacing((1.0, 1.0, 1.0))
    ct_img.SetOrigin((0.0, 0.0, 0.0))

    # MR = CT 沿 x 平移。np.roll(...,+s,axis=2) 使 new[i]=old[i-s]，
    # 即 MR(q) = CT(q - s*ex)，正是我们要的。
    mr_arr = np.roll(arr, shift=shift_x, axis=2)        # axis 2 == x
    mr_img = sitk.GetImageFromArray(mr_arr)
    mr_img.CopyInformation(ct_img)

    return ct_img, mr_img


def make_field(ref: sitk.Image, vector_xyz: tuple[float, float, float]) -> sitk.Image:
    """在 ref 的网格上生成一个常数形变场。"""
    size_xyz = ref.GetSize()
    comp = np.zeros((size_xyz[2], size_xyz[1], size_xyz[0], 3), dtype=np.float32)
    for c in range(3):
        comp[..., c] = vector_xyz[c]
    fld = sitk.GetImageFromArray(comp, isVector=True)
    fld.CopyInformation(ref)
    return fld


def as_label(img: sitk.Image) -> np.ndarray:
    return np.rint(sitk.GetArrayFromImage(img)).astype(np.int32)


# --------------------------------------------------------------------------
def main() -> int:
    print("=" * 68)
    print("评测脚本自测 —— 验证形变场方向与 DSC/DSC30 口径")
    print("=" * 68)

    ct_img, mr_img = make_synthetic(shift_x=6)
    ct_arr = as_label(ct_img)

    # ---- 1. 正确方向的形变场 → DSC 应为 1.0 ----
    print("\n[1] 正确方向 field = (+6, 0, 0)（把 MR 拉回 CT）")
    fld_ok = make_field(ct_img, (6.0, 0.0, 0.0))
    warped = as_label(warp_mr_label_to_ct(mr_img, fld_ok, ct_img, "selftest"))
    d_liver = dice(ct_arr == 1, warped == 1)
    d_spleen = dice(ct_arr == 2, warped == 2)
    check("肝脏 DSC ≈ 1.0", d_liver is not None and d_liver > 0.999,
          f"= {d_liver:.6f}")
    check("脾脏 DSC ≈ 1.0", d_spleen is not None and d_spleen > 0.999,
          f"= {d_spleen:.6f}")

    # ---- 2. 零形变场 → 应为平移导致的错配（明显低于 1） ----
    print("\n[2] 零形变场 field = (0,0,0) → 应当明显错配")
    fld_zero = make_field(ct_img, (0.0, 0.0, 0.0))
    warped0 = as_label(warp_mr_label_to_ct(mr_img, fld_zero, ct_img, "selftest"))
    d0 = dice(ct_arr == 1, warped0 == 1)
    check("零形变场 DSC < 0.95（说明确实没对上）",
          d0 is not None and d0 < 0.95, f"= {d0:.4f}")

    # ---- 3. 反向形变场 → 应比正确方向差 ----
    print("\n[3] 反向形变场 field = (-6, 0, 0) → 应当更差")
    fld_bad = make_field(ct_img, (-6.0, 0.0, 0.0))
    warped_b = as_label(warp_mr_label_to_ct(mr_img, fld_bad, ct_img, "selftest"))
    db = dice(ct_arr == 1, warped_b == 1)
    check("反向场 DSC 明显低于正确场",
          db is not None and d_liver is not None and db < d_liver - 0.1,
          f"{db:.4f} < {d_liver:.4f}")

    # ---- 4. 器官缺失 → 返回 None（跳过，不污染均值） ----
    print("\n[4] 器官在两侧都不存在 → 应返回 None")
    check("空 vs 空 → None", dice(np.zeros((4, 4), bool), np.zeros((4, 4), bool)) is None)
    check("空 vs 非空 → 0.0", dice(np.zeros((4, 4), bool), np.ones((4, 4), bool)) == 0.0)

    # ---- 5. DSC30 口径：升序 + 向上取整 ----
    print("\n[5] DSC30 口径（8 例测试集 → ceil(2.4)=3 例最差）")
    # 8 个分数：0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8
    scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    v, k = dsc30(scores)
    check("取 3 例", k == 3, f"k={k}")
    check("DSC30 = 最差3例均值 = 0.2", abs(v - 0.2) < 1e-9, f"= {v:.4f}")

    v5, k5 = dsc30([0.1, 0.2, 0.3, 0.4, 0.5])
    check("5 例 → ceil(1.5)=2 例", k5 == 2, f"k={k5}")

    # ---- 6. 几何不一致 / 分量数不对 → 必须报错 ----
    print("\n[6] 异常输入应当报错（防止静默出错）")
    bad_field = sitk.GetImageFromArray(np.zeros((32, 32, 32, 3), np.float32), isVector=True)
    bad_field.SetSpacing((1.0, 1.0, 1.0))
    try:
        warp_mr_label_to_ct(mr_img, bad_field, ct_img, "selftest")
        check("几何不一致应抛错", False, "没有抛错！")
    except ValueError:
        check("几何不一致应抛错", True)

    scalar_field = sitk.GetImageFromArray(np.zeros((64, 64, 64), np.float32))
    scalar_field.CopyInformation(ct_img)
    try:
        warp_mr_label_to_ct(mr_img, scalar_field, ct_img, "selftest")
        check("非3分量应抛错", False, "没有抛错！")
    except ValueError:
        check("非3分量应抛错", True)

    # ---- 7. 端到端：写盘 → CLI 评测 ----
    print("\n[7] 端到端（写 NIfTI → 调 dsc_eval CLI）")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for sub in ("pred", "ct", "ct_label", "mr_label"):
            (td / sub).mkdir()
        sitk.WriteImage(ct_img, str(td / "ct" / "test_01.nii.gz"))
        sitk.WriteImage(ct_img, str(td / "ct_label" / "test_01.nii.gz"))
        sitk.WriteImage(mr_img, str(td / "mr_label" / "test_01.nii.gz"))
        sitk.WriteImage(fld_ok, str(td / "pred" / "test_01.nii.gz"))

        from dsc_eval import main as eval_main
        rc = eval_main([
            "--pred-dir", str(td / "pred"),
            "--ct", str(td / "ct"),
            "--ct-label", str(td / "ct_label"),
            "--mr-label", str(td / "mr_label"),
            "--out", str(td / "report.csv"),
            "--quiet",
        ])
        check("CLI 返回 0", rc == 0)
        check("CSV 已生成", (td / "report.csv").exists())

    # ---- 汇总 ----
    print("\n" + "=" * 68)
    n_ok = sum(_results)
    print(f"结果: {n_ok}/{len(_results)} 通过")
    if n_ok == len(_results):
        print("[OK] 全部通过 —— 形变场方向约定与 DSC/DSC30 口径实现正确。")
        return 0
    print("[X] 有失败项，先修好再用它做决策。")
    return 1


if __name__ == "__main__":
    sys.exit(main())
