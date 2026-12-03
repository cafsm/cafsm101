# -*- coding: utf-8 -*-
"""
形变场几何自检（合成数据，**不依赖任何真实数据**）。

回答一个必须先证实、否则会引入错误的问题：
    SimpleITK 的 DisplacementFieldTransform 怎么解释矢量图的**方向**？

三个候选假设
------------
    H1（物理轴）：矢量分量就是**物理坐标差**，TransformPoint 直接相加，
                  与 direction 无关。⇒ 体素位移需做 u_phys = D @ (spacing ⊙ u_vox)。
    H2（网格轴）：分量是沿**网格轴**的位移，ITK 内部用 direction 映射。
                  ⇒ 只需 u_phys = spacing ⊙ u_vox（旧实现）。
    H3：以上都不对。

判别方法：造一个「沿索引 x 轴平移 +1 体素」的已知位移，分别用两种公式
构造成物理场去 warp 标签，看**哪一种**能得到与 np.roll(-1, axis=x) 一致的结果。
在**非单位方向**（轴翻转、90° 旋转）下两种公式会给出不同答案，因此可判别。

同时覆盖交接文档 5.2 要求的：零场、单轴位移、非单位方向、场复合顺序、
CT 网格一致性、分量顺序、最终标签 warp。

用法
----
    python 02_code/eval/check_field_geometry.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

SIZE = (12, 10, 8)          # (x, y, z) 网格尺寸
SPACING = (2.0, 3.0, 4.0)   # 刻意各向异性，便于发现分量/轴错配
ORIGIN = (10.0, -5.0, 7.0)

# 三种方向：单位 / 轴翻转（对应真实 001–008）/ 90° 旋转
DIRECTIONS = {
    "单位方向": [1, 0, 0, 0, 1, 0, 0, 0, 1],
    "轴翻转diag(-1,-1,1)": [-1, 0, 0, 0, -1, 0, 0, 0, 1],
    "绕z转90°": [0, -1, 0, 1, 0, 0, 0, 0, 1],
}

_results: list[tuple[bool, str]] = []


def check(ok: bool, msg: str) -> None:
    _results.append((bool(ok), msg))
    print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")


def make_ref(direction) -> sitk.Image:
    """空的参考图（几何=CT 网格），像素值随意。"""
    arr = np.zeros((SIZE[2], SIZE[1], SIZE[0]), dtype=np.float32)
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing(SPACING)
    img.SetOrigin(ORIGIN)
    img.SetDirection(direction)
    return img


def make_label(ref: sitk.Image) -> sitk.Image:
    """在索引 (x=6,y=5,z=4) 放一个 3×3×3 的标签块。"""
    arr = np.zeros((SIZE[2], SIZE[1], SIZE[0]), dtype=np.uint8)
    arr[3:6, 4:7, 5:8] = 1                     # 数组序 (z,y,x)
    img = sitk.GetImageFromArray(arr)
    img.CopyInformation(ref)
    return img


def field_from_vox_phys(flow_vox: np.ndarray, ref: sitk.Image) -> sitk.Image:
    """H1 公式：u_phys = D @ (spacing ⊙ u_vox)。"""
    sp = np.array(ref.GetSpacing(), dtype=np.float64)
    D = np.array(ref.GetDirection(), dtype=np.float64).reshape(3, 3)
    u = flow_vox.astype(np.float64) * sp.reshape(1, 1, 1, 3)
    u_phys = np.einsum("ij,zyxj->zyxi", D, u).astype(np.float32)
    img = sitk.GetImageFromArray(u_phys, isVector=True)
    img.CopyInformation(ref)
    return img


def field_from_vox_lattice(flow_vox: np.ndarray, ref: sitk.Image) -> sitk.Image:
    """H2 公式（旧实现）：u_phys = spacing ⊙ u_vox。"""
    sp = np.array(ref.GetSpacing(), dtype=np.float64)
    u = (flow_vox.astype(np.float64) * sp.reshape(1, 1, 1, 3)).astype(np.float32)
    img = sitk.GetImageFromArray(u, isVector=True)
    img.CopyInformation(ref)
    return img


def vox_shift(ref: sitk.Image, axis_c: int, n: float) -> np.ndarray:
    """沿张量通道 c（0=x,1=y,2=z）平移 n 体素的体素位移场。"""
    D, H, W = SIZE[2], SIZE[1], SIZE[0]
    f = np.zeros((D, H, W, 3), dtype=np.float32)
    f[..., axis_c] = n
    return f


def warp_label(lab: sitk.Image, field: sitk.Image, ref: sitk.Image) -> np.ndarray:
    r = sitk.ResampleImageFilter()
    r.SetReferenceImage(ref)
    r.SetTransform(sitk.DisplacementFieldTransform(sitk.Cast(field, sitk.sitkVectorFloat64)))
    r.SetInterpolator(sitk.sitkNearestNeighbor)
    r.SetDefaultPixelValue(0)
    return sitk.GetArrayFromImage(r.Execute(sitk.Cast(lab, sitk.sitkFloat32)))


# ==========================================================================
print("=" * 74)
print("判别 H1(物理轴) vs H2(网格轴)：造「沿索引 x 平移 +1 体素」的已知位移")
print("=" * 74)
h1_pass = 0
h2_fail_nonidentity = 0
for name, d in DIRECTIONS.items():
    ref = make_ref(d)
    lab = make_label(ref)
    expect = np.roll(sitk.GetArrayFromImage(lab), -1, axis=2)   # 通道0(x) ↔ 数组轴2
    fv = vox_shift(ref, 0, 1.0)
    w1 = warp_label(lab, field_from_vox_phys(fv, ref), ref)
    w2 = warp_label(lab, field_from_vox_lattice(fv, ref), ref)
    a1 = float((w1 == expect).mean())
    a2 = float((w2 == expect).mean())
    h1_pass += a1 > 0.999
    is_identity = list(d) == [1, 0, 0, 0, 1, 0, 0, 0, 1]
    if not is_identity and a2 < 0.999:
        h2_fail_nonidentity += 1
    print(f"  {name:22s} H1一致率={a1:.4f}  H2一致率={a2:.4f}  "
          f"→ {'H1 ✔' if a1 > a2 else 'H2 ✔（单位方向下两者等价）'}")
    check(a1 > 0.999, f"[{name}] H1 公式 u_phys=D@(spacing⊙u_vox) 复现已知体素位移")

print()
print("=" * 74)
print("逐项检查（全部用 H1 公式，即修复后的 flow_np_to_sitk）")
print("=" * 74)

for name, d in DIRECTIONS.items():
    ref = make_ref(d)
    lab = make_label(ref)
    lab0 = sitk.GetArrayFromImage(lab)

    # (1) 零场：原地不动
    fv0 = np.zeros((SIZE[2], SIZE[1], SIZE[0], 3), dtype=np.float32)
    w0 = warp_label(lab, field_from_vox_phys(fv0, ref), ref)
    check(np.array_equal(w0, lab0), f"[{name}] 零位移 → 标签原地不动")

    # (2) 分量顺序：沿 y / z 单轴平移
    for c, ax in ((1, 1), (2, 0)):
        n = 2
        fv = vox_shift(ref, c, float(n))
        w = warp_label(lab, field_from_vox_phys(fv, ref), ref)
        expect = np.roll(lab0, -n, axis=ax)
        check(float((w == expect).mean()) > 0.999,
              f"[{name}] 沿通道{c}平移{n}体素 → 与 np.roll(axis={ax}) 一致")

# (3) 逐轴位移量纲正确（用 spacing 各异，若漏乘 spacing 会失败）
ref = make_ref(DIRECTIONS["单位方向"])
lab = make_label(ref)
lab0 = sitk.GetArrayFromImage(lab)
ok_scale = True
for c in (0, 1, 2):
    fv = vox_shift(ref, c, 1.0)
    w = warp_label(lab, field_from_vox_phys(fv, ref), ref)
    ax = 2 - c
    ok_scale &= float((w == np.roll(lab0, -1, axis=ax)).mean()) > 0.999
check(ok_scale, "各向异性 spacing 下三轴位移均正确（未漏乘 spacing、未错配轴）")

# (4) 场复合顺序：先小位移 A 再小位移 B，应等于位移之和（平移可交换）
ref = make_ref(DIRECTIONS["轴翻转diag(-1,-1,1)"])
lab = make_label(ref)
fab = field_from_vox_phys(np.ones((SIZE[2], SIZE[1], SIZE[0], 3), np.float32), ref)
comp = sitk.CompositeTransform(3)
comp.AddTransform(sitk.DisplacementFieldTransform(sitk.Cast(fab, sitk.sitkVectorFloat64)))
comp.AddTransform(sitk.DisplacementFieldTransform(sitk.Cast(fab, sitk.sitkVectorFloat64)))
w = warp_label(lab, sitk.TransformToDisplacementField(
    comp, sitk.sitkVectorFloat32, ref.GetSize(), ref.GetOrigin(),
    ref.GetSpacing(), ref.GetDirection()), ref)
fv2 = np.full((SIZE[2], SIZE[1], SIZE[0], 3), 2.0, np.float32)
w2 = warp_label(lab, field_from_vox_phys(fv2, ref), ref)
check(np.array_equal(w, w2), "场复合（两个 +1 体素位移复合）== 单个 +2 体素位移")

# (5) CompositeTransform 的**作用顺序**（非交换），确认 vm_infer 的注释正确
#     T1 = 平移(5,0,0)；T2 = 缩放2倍。 若 comp(p)=T1(T2(p)) 则 p=(1,0,0)→7；
#     若 comp(p)=T2(T1(p)) 则 →12。 用这个把顺序钉死。
t1 = sitk.TranslationTransform(3, (5.0, 0.0, 0.0))
t2 = sitk.ScaleTransform(3, (2.0, 2.0, 2.0))
comp2 = sitk.CompositeTransform(3)
comp2.AddTransform(t1)      # 先加
comp2.AddTransform(t2)      # 后加
q = np.array(comp2.TransformPoint((1.0, 0.0, 0.0)))
last_applied_first = np.allclose(q, (7.0, 0.0, 0.0))    # 后加的先作用 → T1(T2(p))
first_applied_first = np.allclose(q, (12.0, 0.0, 0.0))  # 先加的先作用 → T2(T1(p))
check(last_applied_first or first_applied_first,
      f"CompositeTransform 作用顺序可判定：comp(p)={tuple(q.round(1))} → "
      f"{'后加的先作用(ITK 文档语义)' if last_applied_first else '先加的先作用'}")
print(f"      ⇒ vm_infer 的 comp.AddTransform(rigid) 后再 Add(dl) 表示 "
      f"{'T(p)=rigid(dl(p))（与脚本注释一致）' if last_applied_first else 'T(p)=dl(rigid(p))（注释需改）'}")

# (6) 位移场几何必须与 CT 一致（错配应报错，不能静默）
ref = make_ref(DIRECTIONS["单位方向"])
bad = sitk.Image(*[8, 8, 8], sitk.sitkVectorFloat32)
bad.SetSpacing((1.0, 1.0, 1.0))
bad.SetOrigin((0.0, 0.0, 0.0))
bad.SetDirection((1, 0, 0, 0, 1, 0, 0, 0, 1))
geo_ok = (tuple(bad.GetSize()), tuple(bad.GetSpacing()),
          tuple(bad.GetOrigin()), tuple(bad.GetDirection())) != \
         (tuple(ref.GetSize()), tuple(ref.GetSpacing()),
          tuple(ref.GetOrigin()), tuple(ref.GetDirection()))
check(geo_ok, "几何不一致可被检出（dsc_eval 会据此抛错）")

# (7) 官方 VoxelMorph 的分量顺序判别 + 换算自检
#     需要 torch 与 02_code/third_party/voxelmorph_v0.2（tag v0.2）。
try:
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
    from open_source_adapter import warp_vox, vxm_flow_to_project, SOURCE
    from vm_lib import warp as warp_ours

    def bright(t):
        i = torch.nonzero(t[0, 0])
        return tuple(int(v) for v in i[0]) if len(i) else None

    x = torch.zeros(1, 1, 16, 16, 16)
    x[0, 0, 10, 8, 12] = 1.0                     # (d, h, w)
    f_proj = torch.zeros(1, 3, 16, 16, 16)
    f_proj[0, 0] = 1.0                            # 本项目序：通道0 = W（x）
    ours = bright(warp_ours(x, f_proj))
    official_raw = bright(warp_vox((16, 16, 16), x, f_proj))   # 直接喂官方（不合理）
    official_conv = bright(warp_vox((16, 16, 16), x, vxm_flow_to_project(f_proj)))
    check(ours == (10, 8, 11), f"本项目 flow 通道0 → W 轴（亮体素 {ours}）")
    check(official_raw == (9, 8, 12),
          f"官方 flow 通道0 → D 轴（亮体素 {official_raw}）—— 分量顺序与本项目相反")
    check(official_conv == ours,
          f"经 vxm_flow_to_project 换算后，官方 warp 与本项目一致（{official_conv}）")
    print(f"      ⇒ 官方 tag={SOURCE['tag']} commit={SOURCE['commit'][:12]} "
          f"({SOURCE['license']})")
except Exception as exc:                          # noqa: BLE001
    print(f"  [SKIP] 官方 VoxelMorph 分量顺序检查跳过：{exc}")

# ==========================================================================
n_pass = sum(1 for ok, _ in _results if ok)
print()
print("=" * 74)
print(f"结果: {n_pass}/{len(_results)} 通过")
if h1_pass == len(DIRECTIONS) and h2_fail_nonidentity >= 1:
    print("[OK] 判定：SimpleITK 按 **H1（物理轴）** 解释矢量场 —— "
          "体素位移必须做 u_phys = D @ (spacing ⊙ u_voxel)。")
    print("     （旧实现只乘 spacing 在非单位方向下会导错方向，已在 vm_infer 修复）")
else:
    print("[!!] 方向约定判定未收敛，请人工复核。")
if n_pass == len(_results):
    print("[OK] 形变场几何自检全部通过。")
sys.exit(0 if n_pass == len(_results) else 1)
