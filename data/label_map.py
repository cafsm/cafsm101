# -*- coding: utf-8 -*-
"""
标签重映射 —— 把两个子集不同的标签编码统一到项目内部约定。

背景（实测，见 report/01_数据集实测报告.md）
--------------------------------------------
主办方数据里有两个子集，**标签编码互相冲突**：

    子集 A  train/001–008   (BCV/TCIA)  1=肝  2=脾  3=右肾  4=左肾
    子集 B  train/009–024   (主办方)    1=双肾  2=脾  3=肝

直接混用会让模型看到的 `1` 有时是肝、有时是双肾 → 训练必然失败。

项目内部统一约定
----------------
    0 = 背景
    1 = 肝脏
    2 = 脾脏
    3 = 肾脏（左右合并）

用法
----
    from label_map import remap_labels, subset_of, CANONICAL

    arr2 = remap_labels(arr, subset_of("001"))     # -> 统一编码
"""

from __future__ import annotations

import re

CANONICAL = {0: "background", 1: "liver", 2: "spleen", 3: "kidney"}

# 各子集 原始值 -> 统一值
REMAP = {
    # BCV/TCIA：1 肝、2 脾、3 右肾、4 左肾
    "bcv": {0: 0, 1: 1, 2: 2, 3: 3, 4: 3},
    # 主办方：1 双肾、2 脾、3 肝
    "self": {0: 0, 1: 3, 2: 2, 3: 1},
}


def subset_of(case: str) -> str:
    """
    由病例编号判断属于哪个子集。

    '001'..'008' -> 'bcv'
    '009'..'024' -> 'self'
    也接受 'pair_001' / 'train/001' 之类的写法。
    """
    m = re.search(r"(\d{1,4})", str(case))
    if not m:
        raise ValueError(f"无法从 {case!r} 解析病例编号")
    n = int(m.group(1))
    if 1 <= n <= 8:
        return "bcv"
    if 9 <= n <= 24:
        return "self"
    raise ValueError(f"病例编号 {n} 不在已知范围内（1–24）")


def remap_array(arr, subset: str):
    """按子集把标签数组重映射到统一编码。"""
    import numpy as np

    if subset not in REMAP:
        raise ValueError(f"未知子集 {subset!r}，可选 {list(REMAP)}")
    table = REMAP[subset]
    out = np.zeros_like(arr)
    for src, dst in table.items():
        if src == 0:
            continue
        out[arr == src] = dst
    unknown = set(np.unique(arr).tolist()) - set(table)
    if unknown:
        raise ValueError(
            f"子集 {subset} 出现未预期的标签值 {sorted(unknown)}，"
            f"预期 {sorted(table)} —— 请先核对数据，不要盲目继续"
        )
    return out


def remap_labels(arr, subset: str):
    """remap_array 的别名，语义更清楚。"""
    return remap_array(arr, subset)


if __name__ == "__main__":
    import numpy as np

    # 用合成数组自测：两个子集应当映射到同一个统一编码
    #
    # 统一后希望得到：1=肝(一角), 2=脾(另一角), 3=肾(中央)
    canon = np.zeros((10, 10, 10), np.uint8)
    canon[0:3, 0:3, 0:3] = 1     # 肝
    canon[7:10, 7:10, 7:10] = 2  # 脾
    canon[4:6, 4:6, 4:6] = 3     # 肾

    # 反向造出两个子集的原始编码
    a = np.zeros_like(canon)     # BCV：1肝 2脾 3右肾 4左肾
    a[canon == 1] = 1
    a[canon == 2] = 2
    a[canon == 3] = 3

    b = np.zeros_like(canon)     # 主办方：1双肾 2脾 3肝
    b[canon == 1] = 3
    b[canon == 2] = 2
    b[canon == 3] = 1

    ra = remap_labels(a, subset_of("001"))
    rb = remap_labels(b, subset_of("009"))

    ok = np.array_equal(ra, canon) and np.array_equal(rb, canon)
    print("子集判定:", subset_of("001"), subset_of("024"), subset_of("pair_017"))
    print("BCV 重映射:", "OK" if np.array_equal(ra, canon) else "FAIL")
    print("主办方重映射:", "OK" if np.array_equal(rb, canon) else "FAIL")
    print("两个子集映射后一致:", "OK" if np.array_equal(ra, rb) else "FAIL")
    raise SystemExit(0 if ok else 1)
