# -*- coding: utf-8 -*-
"""
受控对照的推理/导出入口：支持官方 VoxelMorph（B*）与本项目自实现（C0）。

与 `vm_infer.py` 的唯一区别是**网络构造与 flow 分量序**：
    arch='os'   → 官方 VxmDense；官方 flow 序 (D,H,W)，经 vxm_flow_to_project 换成 (x,y,z)
    arch='ours' → vm_lib.UNet3D；已是 (x,y,z)
导出末端完全复用 `vm_infer.export_from_flow`（含刚性复合与几何修正）。

用法
----
    python 02_code/models/vm_infer_os.py --ckpt 06_tmp/experiments/B1_foldA/best.pt \
        --analysis 01_data/analysis_imageonly_v1 --aligned 01_data/aligned_v1 \
        --cases 021,022,023,024 --out 06_tmp/experiments/B1_foldA/fields
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.vm_infer import export_from_flow  # noqa: E402
from models.vm_train_os import build_model, forward_flow  # noqa: E402

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--analysis", required=True)
    ap.add_argument("--aligned", required=True)
    ap.add_argument("--cases", default="017,018,019,020,021,022,023,024")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", default="cuda")
    ap.add_argument("--global-tx", default=None,
                    help="解析全局变换目录（默认 <aligned>/global_tx）")
    ap.add_argument("--export-method", default="auto",
                    choices=["auto", "global_tx", "rigid"],
                    help="导出复合方式：global_tx=解析复合（修复版），"
                         "rigid=旧有限场复合（仅对照）")
    ap.add_argument("--allow-preproc-mismatch", action="store_true",
                    help="显式允许 checkpoint 与当前预处理缓存版本不一致（默认拒绝）")
    args = ap.parse_args()

    device = args.gpu if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = ck["args"]
    arch = cfg.get("arch", "ours")
    inshape = tuple(cfg.get("inshape", [96, 96, 96]))

    # 🔴 预处理缓存绑定（审查 §9.5；2026-10-17 P0-1 重写）
    #    checkpoint 应与**预处理算法**绑定，而不是与"这批数据里有哪几例"绑定。
    #    旧版绑的是 sha256(整张 _meta.json)，而 _meta.json 含 cases/n_cases，
    #    ⇒ 测试集（test_01..test_08）一进来指纹必变、推理被误拒（P0 bug）。
    #    现在：新 checkpoint 用**算法指纹**（数据无关）强校验；
    #          旧 checkpoint 没有算法指纹，退化为只校验预处理版本串（并显式告警）。
    if not args.allow_preproc_mismatch:
        from common.preproc_id import algo_fingerprint, read_meta, sha256_file
        meta_path = Path(args.analysis) / "_meta.json"
        cur_meta = read_meta(args.analysis)
        if cur_meta is None:
            print(f"[X] 找不到或无法解析 {meta_path}，无法校验预处理指纹。"
                  f"加 --allow-preproc-mismatch 可跳过。")
            return 2
        cur_algo = cur_meta.get("algo_sha256") or algo_fingerprint(cur_meta)
        want_algo = cfg.get("preproc_algo_sha256")
        if want_algo:
            # ---- 新 checkpoint：严格的算法指纹，与病例集合无关 ----
            if cur_algo != want_algo:
                print(f"[X] 预处理**算法**指纹不匹配：checkpoint={want_algo} 当前={cur_algo}。\n"
                      f"    这表示预处理算法本身不同（间距/尺寸/归一化/方向），不是病例集合不同。\n"
                      f"    如确属有意的跨缓存兼容性实验，请加 --allow-preproc-mismatch。")
                return 2
        else:
            # ---- 旧 checkpoint：没有算法指纹，只能校验版本串 ----
            want_ver = cfg.get("preproc_version")
            cur_ver = cur_meta.get("preproc_version")
            # 历史兼容：旧 ckpt 的 preproc_version 误记成了**目录名**
            # （如 'analysis_imageonly_v1'），而 _meta.json 里是算法常量
            # （如 'imageonly_v1'）⇒ 两边都剥掉 'analysis_' 前缀再比。
            # 这样：算法没变、只是目录/病例集合变了 → 放行；
            #       算法变了（PREPROC_VERSION 升到 v2 等） → 仍然拒绝。
            def _norm_ver(s):
                s = (s or "").strip()
                return s[len("analysis_"):] if s.startswith("analysis_") else s
            ok_ver = (not want_ver) or (not cur_ver) or _norm_ver(want_ver) in (
                _norm_ver(cur_ver), _norm_ver(Path(args.analysis).name))
            if not ok_ver:
                print(f"[X] 预处理版本不匹配：checkpoint 训练于 '{want_ver}'，"
                      f"当前缓存是 '{cur_ver}'（目录 {Path(args.analysis).name}）。\n"
                      f"    加 --allow-preproc-mismatch 可跳过（须在报告中标注为兼容性实验）。")
                return 2
            same_data = bool(cfg.get("preproc_meta_sha256")) and \
                cfg.get("preproc_meta_sha256") == sha256_file(meta_path)
            if not same_data:
                print(f"[!] 该 checkpoint 是 legacy 版（无算法指纹）："
                      f"只能校验预处理版本串 '{cur_ver}'，无法校验算法参数。\n"
                      f"    病例集合与本批不同属正常（例如新增测试集），不视为错误。")
            else:
                print(f"[OK] legacy checkpoint：整表哈希一致（同一批数据）。")

    # ⚠️ 向后兼容（2026-10-13 参数化修正）：旧 checkpoint 没有 pad_mode 键，
    #    且当时的 "os_scaled" 语义 = 把缩放折进初始化 std（= 现在的 os_reinit）。
    #    新 checkpoint 才有 pad_mode / flow_out_scale 的显式语义。
    new_style = "pad_mode" in cfg
    if not new_style and arch == "os_scaled":
        arch = "os_reinit"
    pad_mode = cfg.get("pad_mode", "zeros" if arch != "ours" else "border")

    model = build_model(arch, inshape, int(cfg.get("int_steps", 0)), device,
                        pad_mode=pad_mode,
                        flow_init_std=float(cfg.get("flow_init_std", 0.02)),
                        flow_out_scale=float(cfg.get("flow_out_scale", 20.0)),
                        seed=None)
    model.load_state_dict(ck["model"])
    model.eval()
    best = ck.get("best", {})
    print(f"载入 {args.ckpt}（arch={arch} pad={pad_mode} 最佳 ep{best.get('epoch')} "
          f"验证 mean {best.get('mean')}）")

    analysis, aligned, out = Path(args.analysis), Path(args.aligned), Path(args.out)
    geoms = json.load(open(analysis / "_geom.json", encoding="utf-8"))
    from common.caseid import norm_pair_case
    cases = [norm_pair_case(c) for c in args.cases.split(",") if c.strip()]
    for c in cases:
        ct = np.load(analysis / f"{c}_ct.npy").astype(np.float32)
        mr = np.load(analysis / f"{c}_mr.npy").astype(np.float32)
        x = torch.from_numpy(np.stack([ct, mr], 0)).unsqueeze(0).to(device)
        with torch.no_grad():
            flow, _ = forward_flow(model, x, arch)
        flow_np = flow[0].cpu().numpy().transpose(1, 2, 3, 0)      # (D,H,W,3)
        export_from_flow(c, flow_np, geoms[c], aligned, out,
                         global_tx=Path(args.global_tx) if args.global_tx else None,
                         method=args.export_method)
        print(f"  {c} → {out / (c + '.nii.gz')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
