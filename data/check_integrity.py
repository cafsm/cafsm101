# -*- coding: utf-8 -*-
"""
数据文件完整性检查（**静默截断**专用）。

为什么需要
----------
`.nii.gz` 若被截断，gzip 尾部 CRC/长度校验会失败，但
**SimpleITK / ITK 仍能「成功」读出图**，并把缺失的尾部**静默补 0** ——
看不出任何异常，直到配准/DSC 莫名其妙变差。

本脚本对每个文件检查：
    1) （压缩档）gzip 流完整性（CRC + ISIZE）
    2) NIfTI 头声明的数据长度 vs 实际字节数
    3) （未压缩档）NIfTI magic 是否为 "n+1"

用法
----
    python 02_code/data/check_integrity.py [根目录 默认 01_data]
"""

from __future__ import annotations

import gzip
import struct
import sys
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# NIfTI datatype 码 → 每体素字节数
DTYPE_BYTES = {2: 1, 4: 2, 8: 4, 16: 4, 64: 8, 256: 1, 512: 2, 768: 4, 1024: 8,
               1280: 8, 1536: 16, 1792: 16, 2560: 8, 7: 1}


def read_valid_bytes(path: Path) -> bytes:
    """尽量取出有效内容；压缩档即使尾部 CRC 坏掉，也把**已解出的部分**留下。"""
    import zlib
    raw = path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        d = zlib.decompressobj(16 + zlib.MAX_WBITS)
        out, CH = b"", 1 << 20
        for i in range(0, len(raw), CH):
            try:
                out += d.decompress(raw[i:i + CH])
            except Exception:                 # 截断/CRC 坏：保留已解出的部分
                break
        return out
    return raw


def check_one(path: Path) -> dict:
    info = {"file": str(path), "size": path.stat().st_size,
            "compressed": False, "gzip_ok": None,
            "nifti_ok": None, "declared": None, "actual": None, "note": ""}
    raw = path.read_bytes()
    comp = raw[:2] == b"\x1f\x8b"
    info["compressed"] = comp
    if comp:
        info["gzip_ok"] = gzip.decompress(raw) is not None if _gz_ok(raw) else False
        data = read_valid_bytes(path)
    else:
        data = raw

    if len(data) < 348:
        info["note"] = "内容不足 348 字节，不是 NIfTI"
        return info
    if data[344:348] != b"n+1\x00":
        info["note"] = f"NIfTI magic 异常: {data[344:348]!r}"
        return info

    dim = struct.unpack("<8h", data[40:56])
    dt = struct.unpack("<h", data[70:72])[0]
    vox_offset = int(struct.unpack("<f", data[108:112])[0])
    nd = int(dim[0])
    nvox = 1
    for i in range(1, nd + 1):
        nvox *= int(dim[i])
    bpp = DTYPE_BYTES.get(dt, 0)
    declared = int(vox_offset) + nvox * bpp
    info["declared"] = declared
    info["actual"] = len(data)
    info["nifti_ok"] = len(data) >= declared
    if not info["nifti_ok"]:
        info["note"] = f"缺 {declared - len(data)} 字节（{100*(1-len(data)/declared):.1f}%）"
    return info


def _gz_ok(raw: bytes) -> bool:
    try:
        gzip.decompress(raw)
        return True
    except Exception:
        return False


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("01_data")
    files = sorted(p for p in root.rglob("*.nii*") if p.is_file()
                   and "_duplicates_quarantine" not in str(p))
    bad, tot = [], len(files)
    for p in files:
        r = check_one(p)
        if r["gzip_ok"] is False or r["nifti_ok"] is False:
            bad.append(r)
    print(f"扫描 {tot} 个文件，**真正有问题 {len(bad)} 个**")
    for r in bad:
        tag = "截断" if r["nifti_ok"] is False else "gzip尾部损坏"
        print(f"  ❌ [{tag}] {r['file']}")
        print(f"       声明 {r['declared']} 字节 / 实际 {r['actual']} 字节  {r['note']}")
    if not bad:
        print("  ✅ 全部完整")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
