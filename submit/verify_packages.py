"""复核 05_submit 下每一个每日打榜包（只读，不改任何文件）。

默认（快）：zip 整体 SHA256、内部结构、逐例哈希 vs SHA256SUMS.txt
--deep  （慢，每包约 1-2 分钟）：额外校验几何是否与原始 ct.nii 完全一致、无 NaN/Inf、位移幅度

用法：
    python 02_code/submit/verify_packages.py            # 快速复核
    python 02_code/submit/verify_packages.py --deep     # 深度复核
    python 02_code/submit/verify_packages.py --test G:/algo_contest/test
"""
import argparse
import hashlib
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUBMIT = ROOT / "05_submit"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def read_sums(p: Path) -> dict:
    out = {}
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        t = line.strip().split()
        if len(t) >= 2 and not line.startswith("#"):
            out[t[-1].lstrip("*").lstrip("./").replace("\\", "/")] = t[0].lower()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deep", action="store_true")
    ap.add_argument("--test", default=str(ROOT / "test"))
    a = ap.parse_args()

    # 允许包内 zip 被改名（如 submission1.zip / submission2.zip），只认 *.zip
    zips = sorted(p for p in SUBMIT.glob("leaderboard_*/*.zip"))
    if not zips:
        print("没找到任何 leaderboard_*/*.zip")
        return 1

    test_root = Path(a.test)
    all_fail = []
    tmp = ROOT / "06_tmp/_verify_packages"
    if a.deep and tmp.exists():
        shutil.rmtree(tmp)

    for z in zips:
        name = z.parent.name
        print(f"\n=== {name} ===")
        print(f"  size   : {z.stat().st_size:,} bytes "
              f"({z.stat().st_size / 2**30:.2f} GiB)")
        print(f"  sha256 : {sha256_file(z)}")

        fails = []
        zf = zipfile.ZipFile(z)
        names = zf.namelist()
        entries = [n for n in names if not n.endswith("/")]
        cases = sorted({n.split("/")[1] for n in entries if n.count("/") >= 2})

        # 结构：只允许 submission/<case>/displacement_field.nii.gz
        for n in entries:
            p = n.split("/")
            if not (len(p) == 3 and p[0] == "submission" and p[2] == "displacement_field.nii.gz"):
                fails.append(f"多余条目 {n}")
        print(f"  cases  : {len(cases)} 个 -> {cases}")

        sums = read_sums(z.parent / "SHA256SUMS.txt")
        if not sums:
            print("  [warn] 缺 SHA256SUMS.txt（建议补）")

        for c in cases:
            raw = zf.read(f"submission/{c}/displacement_field.nii.gz")
            h = hashlib.sha256(raw).hexdigest()
            want = sums.get(f"{c}/displacement_field.nii.gz")
            if want is None:
                fails.append(f"{c}: SHA 清单里没有")
            elif want != h:
                fails.append(f"{c}: SHA 不符")

        if a.deep:
            import numpy as np
            import SimpleITK as sitk

            for c in cases:
                d = tmp / name / c
                d.mkdir(parents=True, exist_ok=True)
                p = d / "f.nii.gz"
                p.write_bytes(zf.read(f"submission/{c}/displacement_field.nii.gz"))
                im = sitk.ReadImage(str(p))
                a_ = sitk.GetArrayFromImage(im)
                ct_path = test_root / c / "ct.nii"
                if not ct_path.exists():
                    fails.append(f"{c}: 找不到 {ct_path}")
                    continue
                ct = sitk.ReadImage(str(ct_path))
                geo = (im.GetSize() == ct.GetSize()
                       and np.allclose(im.GetSpacing(), ct.GetSpacing(), atol=0, rtol=0)
                       and np.allclose(im.GetOrigin(), ct.GetOrigin(), atol=0, rtol=0)
                       and np.allclose(np.array(im.GetDirection()),
                                       np.array(ct.GetDirection()), atol=0, rtol=0))
                if not geo:
                    fails.append(f"{c}: 几何与原始 CT 不一致")
                if im.GetNumberOfComponentsPerPixel() != 3:
                    fails.append(f"{c}: 分量数 != 3")
                if not np.isfinite(a_).all():
                    fails.append(f"{c}: 含 NaN/Inf")
                mag = np.linalg.norm(a_.astype(np.float64), axis=-1)
                print(f"    {c}: |u| max {mag.max():.1f} mm / median {np.median(mag):.1f} mm")

        if fails:
            all_fail += [f"{name}: {f}" for f in fails]
            print(f"  [FAIL] {len(fails)} 项")
            for f in fails[:8]:
                print(f"         - {f}")
        else:
            print("  [ok]   结构 / 逐例 SHA" + (" / 几何 / 数值" if a.deep else "") + " 全部通过")

    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)

    print()
    if all_fail:
        print(f"❌ 共 {len(all_fail)} 项未通过")
        return 1
    print("✅ 所有包均完好")
    return 0


if __name__ == "__main__":
    sys.exit(main())
