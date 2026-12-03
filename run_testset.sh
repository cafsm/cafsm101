#!/usr/bin/env bash
# ============================================================================
# 官方测试集推理入口（无标签、任意病例 ID）—— 一条命令跑完
#
# 用法：
#   bash run_testset.sh <测试集根目录> <输出目录>
#
# 测试集根目录下每个病例一个子目录，文件名需含 ct / mr（标签可选）：
#   test_01/test_01_ct.nii.gz + test_01_mr.nii.gz
#   test_01/test_01_ct.nii    + test_01_mr.nii
#   test_01/img_CT.nii.gz     + img_MR.nii.gz
#
# 🔴 部署集成规则（与本地折外证据的区别，必须在报告里写清）
#   隐藏测试集的新病例**没有折归属**，因此**只用全量模型**：
#       最终场 = 等权平均( FINAL_I5W 的 4 个种子, FINAL2_I5W 的 5 个种子 )
#   折模型（FA/FB）只用于本地折外证据，**不进入真实提交**。
#   本地折外分数（0.8216 / 0.7586）是用 FA/FB 做的「代理」，
#   代理与全量部署的差别在于：全量模型多见过 017–020/021–024 这 8 例。
#
# 全流程确定性：prepare_aligned 固定 --threads 1；所有模型固定 best.pt。
# ============================================================================
set -u
PY="${PY:-python}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1

if [ $# -lt 2 ]; then
  echo "用法：bash run_testset.sh <测试集根目录> <输出目录>"; exit 2
fi
TEST="$1"; OUT="$2"
EXP="${EXP:-exp_i5_weakaug}"
AN="${ANALYSIS_DIR:-$OUT/analysis}"; AL="${ALIGNED_DIR:-$OUT/aligned}"
# 🔴 2026-10-21：ALIGNED_DIR / ANALYSIS_DIR 可复用已有阶段 1 缓存。
#    只改导出方式（如解析全局变换复合修复）时，必须复用同一份配准结果，
#    否则「只改一个因素」的对照失效。global_tx 缺失会自动补跑。

log() { echo "[$(date +%H:%M:%S)] $*"; }
mkdir -p "$OUT"

# MSYS 的 /g/... 路径单独传给原生 exe 会被自动转换，
# 但**逗号拼接的路径列表不会** ⇒ 集成/打包必须显式转成 G:/... 形式。
# （2026-10-20 首次跑官方测试集时踩过：ensemble_fields 读到 "\g\algo_contest\..." 报文件不存在）
winp() { echo "$1" | sed -E 's#^/([a-zA-Z])/#\1:/#'; }

log "=== 0/5 检查测试集与磁盘 ==="
[ -d "$TEST" ] || { echo "[X] 找不到测试集目录：$TEST"; exit 2; }
n_cases=$(find "$TEST" -mindepth 1 -maxdepth 1 -type d | wc -l)
[ "$n_cases" -ge 1 ] || { echo "[X] $TEST 下没有病例子目录"; exit 2; }
log "发现 $n_cases 个病例目录"

# 每个模型每例一个 mm 形变场（约 0.2–0.5 GB/例），9 个模型 × N 例
# ⇒ 8 例约 16–20 GB，另加集成与打包各 1 份。空间不足会写坏文件，先拦。
# 实测：8 例 × 1 模型 ≈ 1.8 GB ⇒ 约 0.25 GB/例/模型；再加集成与打包 ~4 GB
need_gb=$(( n_cases * 9 / 4 + 4 ))
avail_gb=$(df -BG . | awk 'NR==2 {gsub("G","",$4); print $4}')
log "磁盘：需要约 ${need_gb} GB，可用 ${avail_gb} GB"
if [ "${avail_gb:-0}" -lt "$need_gb" ]; then
  echo "[X] 磁盘空间不足：预计需要 ${need_gb} GB，仅剩 ${avail_gb} GB。"
  echo "    请先清理 06_tmp 下的中间场，或减少参与集成的模型数。"
  exit 3
fi

log "=== 1/5 全局配准（含反向候选，--threads 1）==="
if [ -n "${ALIGNED_DIR:-}" ]; then
  [ -d "$AL/ct" ] || { log "[X] ALIGNED_DIR 没有 ct/：$AL"; exit 2; }
  log "复用已有全局配准缓存：$AL（不重跑阶段 1）"
else
  "$PY" models/prepare_aligned.py --root "$TEST" --out "$AL" --threads 1 \
    || { log "❌ 全局配准失败"; exit 1; }
fi

# 解析全局变换（导出端 q=T_global(p+u_local)-p 必需）；缺哪例补哪例
log "=== 1b/5 解析全局变换（global_tx）==="
cases_all=$(ls "$AL/ct" | sed -E 's/\.nii(\.gz)?$//' | paste -sd, -)
need_tx=""
for c in $(echo "$cases_all" | tr ',' ' '); do
  [ -f "$AL/global_tx/$c.json" ] || need_tx="$need_tx,$c"
done
if [ -n "$need_tx" ]; then
  log "补跑解析变换：${need_tx#,}"
  "$PY" models/recover_global_tx.py --root "$(winp "$TEST")" \
    --aligned "$(winp "$AL")" --out "$(winp "$AL/global_tx")" \
    --cases "${need_tx#,}" --threads 1 \
    || { log "❌ 全局变换恢复失败（与旧 rigid_field 不一致？）"; exit 1; }
else
  log "解析全局变换已齐备"
fi

log "=== 2/5 分析网格（96³@4mm，图像驱动中心）==="
if [ -n "${ANALYSIS_DIR:-}" ]; then
  [ -d "$AN" ] || { log "[X] ANALYSIS_DIR 不存在：$AN"; exit 2; }
  log "复用已有分析网格缓存：$AN"
else
  "$PY" models/vm_prep.py --aligned "$AL" --out "$AN" \
    || { log "❌ 分析网格失败"; exit 1; }
fi

# 分析缓存里的文件名是 pair_<case>_ct.npy；集成要用 pair_xxx，推理/打包要用原始 ID
cases_pair=$(ls "$AN" | grep '_ct\.npy$' | sed 's/_ct\.npy$//' | paste -sd, -)
cases_raw=$(echo "$cases_pair" | sed 's/pair_//g')
[ -n "$cases_raw" ] || { log "❌ 分析缓存里没找到病例"; exit 1; }
log "病例：$cases_raw"

log "=== 3/5 全量模型推理（9 个种子，导出方式=${EXPORT_METHOD:-auto}）==="
dirs=()
for d in "$EXP"/FINAL_I5W_s*/ "$EXP"/FINAL2_I5W_s*/; do
  d="${d%/}"
  [ -f "$d/best.pt" ] || continue
  o="$OUT/fields/$(basename "$d")"
  rm -rf "$o"
  log "  $(basename "$d")"
  "$PY" models/vm_infer_os.py --ckpt "$d/best.pt" \
    --analysis "$(winp "$AN")" --aligned "$(winp "$AL")" --cases "$cases_raw" --out "$(winp "$o")" \
    --global-tx "$(winp "$AL/global_tx")" --export-method "${EXPORT_METHOD:-auto}" \
    || { log "❌ 推理失败：$d"; exit 1; }
  dirs+=("$o")
done
[ ${#dirs[@]} -ge 1 ] || { log "❌ 没有任何全量模型"; exit 1; }

log "=== 4/5 集成（${#dirs[@]} 个成员等权平均）==="
wdirs=()
for d in "${dirs[@]}"; do wdirs+=("$(winp "$d")"); done
"$PY" refine_rebuilt/ensemble_fields.py --dirs "$(IFS=,; echo "${wdirs[*]}")" \
  --cases "$cases_pair" \
  --out "$(winp "$OUT/final")" || { log "❌ 集成失败"; exit 1; }

log "=== 5/5 打包提交 ==="
# 位移上限：训练集 C 组最大约 840mm；但官方测试集的坐标系偏移可能接近 2 米
# （2026-10-20 实测 026 = 1981mm，已核实为真实平移）。
# 遇到大偏移数据集时：MAXDISP=2500 bash run_testset.sh ...
MAXDISP="${MAXDISP:-1500}"
"$PY" submit/make_submission.py --fields "$(winp "$OUT/final")" \
  --ct "$(winp "$AL/ct")" --out "$(winp "$OUT/submission")" \
  --cases "$cases_raw" --expect-cases "$cases_raw" \
  --max-disp "$MAXDISP" --warn-disp 1000 \
  --preproc-version imageonly_v1 --source-ckpt "$(winp "$OUT/fields")" \
  --manifest "$(winp "$OUT/submission/manifest.json")" \
  || { log "❌ 打包失败"; exit 1; }

log "✅ 完成：$OUT/submission"
log "⚠️ 上传前请人工核对：官方文件名/单位/坐标系/压缩格式（官方接口尚未发布，勿臆造）"
