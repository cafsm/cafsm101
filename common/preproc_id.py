# -*- coding: utf-8 -*-
"""
预处理缓存的「算法指纹」——把**算法**和**数据身份**彻底分开。

为什么需要（2026-10-17 P0 修复，审查 §三 P0-1）
-------------------------------------------------
原来 checkpoint 绑定的是 `sha256(整个 _meta.json)`。但 `_meta.json` 里既有算法参数，
也有 `cases` / `n_cases` / `n_with_label` 这些**数据身份**，还有 `created` 时间戳。
⇒ 测试集（`test_01`..`test_08`）一进来，病例表必变、哈希必变、推理被误拒。
而推理正是测试集发布后的必经之路。

修法：指纹只覆盖**算法字段**。数据变了不算错，算法变了才是错。

设计文档：`06_tmp/p0_fix_20261017/DESIGN.md`
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

__all__ = ["ALGO_KEYS", "algo_fingerprint", "read_meta", "sha256_file"]

# 只列**算法**字段。刻意排除：
#   cases / n_cases / n_with_label  → 数据身份
#   created                        → 时间戳
#   source_aligned                 → 路径
#   algo_sha256                    → 自身
ALGO_KEYS = ("preproc_version", "center_mode", "spacing_mm", "size",
             "norm", "anatomical_direction")


def algo_fingerprint(meta: dict) -> str:
    """对算法字段做规范化哈希（排序键 + 紧凑分隔符，保证跨机器稳定）。"""
    sub = {k: meta[k] for k in ALGO_KEYS if k in meta}
    blob = json.dumps(sub, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def read_meta(analysis_dir: Path) -> dict | None:
    """读 `_meta.json`；不存在或解析失败返回 None。"""
    p = Path(analysis_dir) / "_meta.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def sha256_file(p: Path) -> str | None:
    """整文件哈希（旧口径，仅用于 legacy checkpoint 的"数据是否同一批"提示）。"""
    p = Path(p)
    if not p.exists():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]
