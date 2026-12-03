# -*- coding: utf-8 -*-
"""
**唯一的** case_id 归一化实现（审查 §9.4：各处 `pair_{c.zfill(3)}` 写法不一致）。

规则（确定性，无歧义）：
    ''            → ''
    'pair_xxx'    → 'pair_xxx'            （已带前缀，原样）
    '12' / '012'  → 'pair_012'            （纯数字 → 零填充到 3 位）
    'test_01'     → 'pair_test_01'        （非纯数字 → 原样加前缀，**不做 zfill**）

⚠️ 最后一条正是旧代码的坑：对 'test_01' 这类非数字 id，`f"pair_{c.zfill(3)}"`
   在长度 ≥3 时恰好没变化，但一旦 id 短于 3（如 'test_1'）或将来命名变化，
   不同脚本就会给出不同的目录名。集中到一处后，全链路只有一个答案。
"""
from __future__ import annotations

__all__ = ["norm_case_id", "norm_pair_case"]


def norm_case_id(c: str) -> str:
    """归一化**裸** case id（不带 pair_ 前缀）：'12' → '012'，'test_01' → 'test_01'。"""
    c = (c or "").strip()
    if not c:
        return ""
    if c.startswith("pair_"):
        c = c[len("pair_"):]
    if c.isdigit():
        return f"{int(c):03d}"
    return c


def norm_pair_case(c: str) -> str:
    """归一化**带前缀**的 case 名：'12' → 'pair_012'，'test_01' → 'pair_test_01'。"""
    c = (c or "").strip()
    if not c:
        return ""
    if c.startswith("pair_"):
        return c
    return f"pair_{norm_case_id(c)}"
