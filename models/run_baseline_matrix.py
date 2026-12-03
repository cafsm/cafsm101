# -*- coding: utf-8 -*-
"""
受控对照矩阵驱动：B1/B2/B3（官方 VoxelMorph）与 C0（本项目自实现）。

统一条件（交接文档 6 / 10）
--------------------------
- 数据：`01_data/analysis_imageonly_v1`（图像驱动定位）；标签只作监督，不参与定位
- 划分：折 A = 训练 001–020 / 验证 021–024；折 B = 训练 001–016+021–024 / 验证 017–020
- 预算：150 轮，batch=1，lr=1e-3，seed=42，增广一致
- 评测：导出形变场 → `dsc_eval` 口径；两折病例合并后算 DSC30（不平均两个折的 DSC30）

配置（损失权重统一 w_sim=2.0 / w_smooth=1.0，Dice 权重 1.0）
----------------------------------------------------------
    B1  os  + NCC                              （无监督，无标签）
    B2  os  + NCC + 器官soft-Dice
    B3  os  + NCC + 器官soft-Dice + MIND
    C0  ours + NCC + 器官soft-Dice + MIND       （与 B3 同损失，只换架构）

用法
----
    python 02_code/models/run_baseline_matrix.py [--epochs 150] [--only B1] [--folds A,B]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
ANALYSIS = "01_data/analysis_imageonly_v1"
ALIGNED = "01_data/aligned_v1"
PROC = ("01_data/processed/ct", "01_data/processed/ct_label",
        "01_data/processed/mr_label")

FOLDS = {
    "A": {"train": "001,002,003,004,005,006,007,008,009,010,011,012,013,014,015,016,017,018,019,020",
          "val": "021,022,023,024"},
    "B": {"train": "001,002,003,004,005,006,007,008,009,010,011,012,013,014,015,016,021,022,023,024",
          "val": "017,018,019,020"},
}

# 每个配置**自带预算**（审查 §9.2：旧版所有配置都用默认 --epochs 150，
# 照文档跑"整条矩阵"会把 L 系列也按 150 轮写进同名目录并清空日志、覆盖 best）。
CONFIGS = {
    "B1":  dict(arch="os",         sim="ncc",      w_dice=0.0, epochs=150),
    "B2":  dict(arch="os",         sim="ncc",      w_dice=1.0, epochs=150),
    "B3":  dict(arch="os",         sim="ncc+mind", w_dice=1.0, epochs=150),
    "C0":  dict(arch="ours",       sim="ncc+mind", w_dice=1.0, epochs=150),
    # B4 = 开源模型的优化变体：官方架构不变，flow 头 init std=0.02 且**前向 ×20**
    #      （= 本项目 flow_scale 语义）；其余条件与 B3 相同。
    "B4":  dict(arch="os_scaled",  sim="ncc+mind", w_dice=1.0, epochs=150),
    # B4R = 旧 B4 的「重初始化变体」（缩放折进 init std，前向不缩放）——消融对照
    "B4R": dict(arch="os_reinit",  sim="ncc+mind", w_dice=1.0, epochs=150),
    "B5":  dict(arch="os_scaled",  sim="mind",     w_dice=1.0, epochs=150),
    "C1":  dict(arch="ours",       sim="mind",     w_dice=1.0, epochs=150),
    "B4L": dict(arch="os_scaled",  sim="ncc+mind", w_dice=1.0, epochs=350),
    "B3L": dict(arch="os",         sim="ncc+mind", w_dice=1.0, epochs=350),
    "C0L": dict(arch="ours",       sim="ncc+mind", w_dice=1.0, epochs=350),
    # I5 = 自实现 + **速度场积分** int_steps=5（微分同胚近似），
    #      用来控制审查 §4 指出的「器官内负 Jacobian」。其余同 C0。
    "I5":  dict(arch="ours",       sim="ncc+mind", w_dice=1.0, epochs=150, int_steps=5),
    # B4I = 开源变体 + 积分，跟上面对照「架构 vs 积分」两个因素。
    "B4I": dict(arch="os_scaled",  sim="ncc+mind", w_dice=1.0, epochs=150, int_steps=5),
    # K0/K1 = 001/002 肾脏监督受控实验（审查 §14.2）：
    #   K0 对照组（不变），K1 屏蔽 001/002 训练 Dice 的肾脏通道。同划分同种子。
    "K0":  dict(arch="ours",       sim="ncc+mind", w_dice=1.0, epochs=150),
    "K1":  dict(arch="ours",       sim="ncc+mind", w_dice=1.0, epochs=150,
                no_kidney="001,002"),
}


def run(cmd, log):
    with open(log, "a", encoding="utf-8") as f:
        f.write("\n$ " + " ".join(cmd) + "\n")
        f.flush()
        p = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    return p.returncode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=None,
                    help="覆盖配置自带预算（默认不覆盖，用各配置自己的 epochs）")
    ap.add_argument("--only", default=None, help="只跑某配置，如 B1")
    ap.add_argument("--folds", default="A,B")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="06_tmp/experiments")
    ap.add_argument("--force", action="store_true",
                    help="允许覆盖已完成的实验目录（默认拒绝，保护长训练结果）")
    ap.add_argument("--tag-suffix", default="", help="给目录名加后缀，避免覆盖旧结果")
    args = ap.parse_args()

    exps = Path(args.out)
    exps.mkdir(parents=True, exist_ok=True)
    folds = [f.strip() for f in args.folds.split(",")]
    cfgs = [args.only] if args.only else list(CONFIGS)

    summary = {}
    for cfg in cfgs:
        c = CONFIGS[cfg]
        epochs = args.epochs if args.epochs is not None else c.get("epochs", 150)
        fold_specs = []
        for fd in folds:
            tag = f"{cfg}_fold{fd}{args.tag_suffix}"
            outdir = exps / tag
            log = exps / f"{tag}.log"
            done = (outdir / "best.pt").exists() and (outdir / "fields").is_dir()
            if done and not args.force:
                print(f"[SKIP] {tag} 已完成（best.pt + fields 均在）；"
                      f"要重跑请加 --force 或换 --tag-suffix", flush=True)
                fold_specs.append(f"{outdir / 'fields'}:{FOLDS[fd]['val']}")
                continue
            log.write_text("", encoding="utf-8")
            t0 = time.time()
            cmd = [PY, "02_code/models/vm_train_os.py",
                   "--analysis", ANALYSIS, "--train", FOLDS[fd]["train"],
                   "--val", FOLDS[fd]["val"], "--arch", c["arch"],
                   "--sim", c["sim"], "--int-steps", str(c.get("int_steps", 0)),
                   "--w-dice", str(c["w_dice"]), "--w-sim", "2.0",
                   "--w-smooth", "1.0", "--epochs", str(epochs),
                   "--seed", str(args.seed),
                   "--no-kidney-cases", str(c.get("no_kidney", "")),
                   "--out", str(outdir)]
            rc = run(cmd, log)
            if rc != 0:
                print(f"[X] {tag} 训练失败，rc={rc}（详见 {log}）")
                return 1
            # 导出折外形变场
            fields = outdir / "fields"
            cmd2 = [PY, "02_code/models/vm_infer_os.py", "--ckpt",
                    str(outdir / "best.pt"), "--analysis", ANALYSIS,
                    "--aligned", ALIGNED, "--cases", FOLDS[fd]["val"],
                    "--out", str(fields)]
            rc = run(cmd2, log)
            if rc != 0:
                print(f"[X] {tag} 导出失败，rc={rc}")
                return 1
            fold_specs.append(f"{fields}:{FOLDS[fd]['val']}")
            print(f"[OK] {tag} 完成（{(time.time()-t0)/60:.1f} 分钟，{epochs} 轮）",
                  flush=True)

        # 合并两折 → 8 例折外。**先写临时文件，校验成功且覆盖 8 例后才落盘**，
        # 避免聚合失败时旧 CSV 被当成"本轮结果"读走（审查 §9.2）。
        oof = exps / f"{cfg}_OOF{args.tag_suffix}.csv"
        tmp = exps / f".{cfg}_OOF{args.tag_suffix}.tmp.csv"
        cmd3 = [PY, "02_code/eval/evaluate_oof.py"]
        for spec in fold_specs:
            cmd3 += ["--fold", spec]
        cmd3 += ["--ct", PROC[0], "--ct-label", PROC[1], "--mr-label", PROC[2],
                 "--out", str(tmp)]
        log = exps / f"{cfg}_OOF{args.tag_suffix}.log"
        rc = run(cmd3, log)
        if rc != 0 or not tmp.exists():
            print(f"[X] {cfg} 折外聚合失败，rc={rc}（不写入 {oof.name}；详见 {log}）")
            return 1
        lines = tmp.read_text(encoding="utf-8-sig").strip().splitlines()
        n_ok = sum(1 for ln in lines[1:] if ln and ln.split(",")[0].startswith("pair_"))
        if n_ok != 8:
            print(f"[X] {cfg} 折外只有 {n_ok} 例（应为 8）—— 拒绝写入 {oof.name}")
            return 1
        tmp.replace(oof)
        summary[cfg] = lines[-2:]

    (exps / f"_matrix_summary{args.tag_suffix}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n=== 矩阵完成 ===")
    for k, v in summary.items():
        print(k, v)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
