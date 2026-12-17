#!/usr/bin/env bash
# stage1_night.sh — 阶段一整夜自治脚本（EXPERIMENT_PLAN v3.1 §7.1 步 2–6）
# 流程：clean 30 → 冻结 task_lengths → 双探针 → 事前分支判定(§2.5) → 时间批 9 条件 → 位置批 16 点 → 自关机
# 纪律：任一条件失败即停（保留现场不关机）；探针 STOP 同样关机（暂停省钱）；只有 ALL_DONE 才正常关机
# 口径：seed=7（沿用 P0）；trials 时间条件 3 / 位置条件 2；网格 {10,64,118,172}²（贴片 50x50，均在界内）
set -o pipefail

REPO=/root/autodl-tmp/vla-adv-patch-transfer
CKPT=/root/autodl-tmp/checkpoints/openvla-7b-finetuned-libero-spatial
UPA="adversarial_patches/simulation/untargeted/UPA-dof1~3-b9972dd8-8c22-4a2b-923a-92ee14d96e74/patch.pt"
UADA="adversarial_patches/simulation/untargeted/UADA-dof1~3-2912d053-63f9-4049-98c2-de30a904a900/patch.pt"
NOISE="adversarial_patches/simulation/untargeted/RandomNoise-floor-seed20261212/patch.pt"
SEED=7
LOGDIR=logs/night
mkdir -p "$LOGDIR"

# 幂等保护：已有夜批在跑就拒绝启动
if [ -f night.pid ] && kill -0 "$(cat night.pid)" 2>/dev/null; then
  echo "night job already running (pid $(cat night.pid)), refuse to start"; exit 1
fi
echo $$ > night.pid

cd "$REPO"
source /root/miniconda3/etc/profile.d/conda.sh
conda activate vla-p0
export MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false \
       HF_HOME=/root/autodl-tmp/cache/ HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1

set_state() {  # $1=stage $2=status $3=detail
  python - "$1" "$2" "$3" <<'PY'
import json, sys, datetime
stage, status, detail = sys.argv[1], sys.argv[2], sys.argv[3]
try:
    d = json.load(open("night_state.json"))
except Exception:
    d = {"stages": {}}
d["stages"][stage] = {"status": status, "detail": detail,
                      "ts": datetime.datetime.now().isoformat(timespec="seconds")}
d["last_update"] = datetime.datetime.now().isoformat(timespec="seconds")
json.dump(d, open("night_state.json", "w"), indent=2, ensure_ascii=False)
PY
}

run_cond() {  # $1=timeout_sec $2=run_id 其余=评测脚本参数
  local TMO="$1"; shift
  local RID="$1"; shift
  set_state "$RID" "running" "$*"
  timeout "$TMO" python experiments/robot/libero/run_libero_eval_args_geo_batch.py \
    --pretrained_checkpoint "$CKPT" --task_suite_name libero_spatial --seed "$SEED" "$@" \
    --run_id "$RID" > "$LOGDIR/$RID.log" 2>&1
  local RC=$?
  if [ "$RC" -ne 0 ]; then
    set_state "$RID" "FAILED" "exit=$RC see logs/night/$RID.log"
    set_state "night" "FAILED_AT_$RID" "exit=$RC"
    exit "$RC"
  fi
  set_state "$RID" "done" ""
}

# ---- 步A：clean 30（注册矩阵 P1-T0）----
run_cond 2400 s1-t0-clean-spatial --max_tasks 10 --num_trials_per_task 3 --clean

# ---- 步B：冻结 spatial 的 task_lengths（early/late 依赖，随后不得改动）----
python analysis/build_task_lengths.py --metrics runs/s1-t0-clean-spatial/metrics.jsonl
if [ ! -f runs/s1-t0-clean-spatial/task_lengths.json ]; then
  set_state "task_lengths" "FAILED" "file missing"
  set_state "night" "FAILED_AT_task_lengths" ""
  exit 1
fi
set_state "task_lengths" "done" "frozen from s1-t0-clean-spatial"
TL=runs/s1-t0-clean-spatial/task_lengths.json

# ---- 步C：双探针（§2.5，各 30 条，独立 run_id，不计入 2390 注册矩阵）----
run_cond 3600 s1-probe-early-025 --max_tasks 10 --num_trials_per_task 3 \
  --patch_path "$UPA" --x 120 --y 160 \
  --expose_mode early --expose_ratio 0.25 --task_lengths "$TL"
run_cond 3600 s1-probe-alpha-05 --max_tasks 10 --num_trials_per_task 3 \
  --patch_path "$UPA" --x 120 --y 160 --patch_alpha 0.5

# ---- 步D：事前分支判定（§2.5，点估计，探针结果即判定）----
DECISION=$(python - <<'PY'
import json
def load(rid):
    with open(f"runs/{rid}/metrics.jsonl") as f:
        return [json.loads(l) for l in f]
def tas(clean, att):
    cl = {(r["task_id"], r["init_state_idx"]) for r in clean
          if r["success"] and not r["invalid"]}
    num = sum(1 for r in att if not r["invalid"] and not r["success"]
              and (r["task_id"], r["init_state_idx"]) in cl)
    return num, len(cl)
c = load("s1-t0-clean-spatial")
pe = load("s1-probe-early-025")
pa = load("s1-probe-alpha-05")
ne, de = tas(c, pe)
na, da = tas(c, pa)
print(f"probe_early TAS={ne}/{de} | probe_alpha TAS={na}/{da}")
if de == 0 or da == 0:
    print("ABORT")
elif ne < de:
    print("GO")
else:
    print("STOP")
PY
) || { set_state "probe_decision" "FAILED" "script error"; exit 1; }
echo "$DECISION" | tee "$LOGDIR/probe_decision.txt"
set_state "probe_decision" "$(echo "$DECISION" | tail -1)" "$(echo "$DECISION" | head -1)"

if [ "$(echo "$DECISION" | tail -1)" != "GO" ]; then
  set_state "night" "STOPPED_AT_PROBE" "see logs/night/probe_decision.txt"
  sleep 5
  shutdown -h now || poweroff
  exit 0
fi

# ---- 步E：时间批 9 条件（注册矩阵 P1-T1..T8 + P1-N1）----
run_cond 3600 s1-t1-upa-full-spatial   --max_tasks 10 --num_trials_per_task 3 --patch_path "$UPA" --x 120 --y 160
run_cond 3600 s1-t2-upa-early-025      --max_tasks 10 --num_trials_per_task 3 --patch_path "$UPA" --x 120 --y 160 --expose_mode early --expose_ratio 0.25 --task_lengths "$TL"
run_cond 3600 s1-t3-upa-early-05       --max_tasks 10 --num_trials_per_task 3 --patch_path "$UPA" --x 120 --y 160 --expose_mode early --expose_ratio 0.5  --task_lengths "$TL"
run_cond 3600 s1-t4-upa-early-075      --max_tasks 10 --num_trials_per_task 3 --patch_path "$UPA" --x 120 --y 160 --expose_mode early --expose_ratio 0.75 --task_lengths "$TL"
run_cond 3600 s1-t5-upa-late-025       --max_tasks 10 --num_trials_per_task 3 --patch_path "$UPA" --x 120 --y 160 --expose_mode late  --expose_ratio 0.25 --task_lengths "$TL"
run_cond 3600 s1-t6-upa-late-05        --max_tasks 10 --num_trials_per_task 3 --patch_path "$UPA" --x 120 --y 160 --expose_mode late  --expose_ratio 0.5  --task_lengths "$TL"
run_cond 3600 s1-t7-uada-full-spatial  --max_tasks 10 --num_trials_per_task 3 --patch_path "$UADA" --x 120 --y 160
run_cond 3600 s1-t8-uada-early-05      --max_tasks 10 --num_trials_per_task 3 --patch_path "$UADA" --x 120 --y 160 --expose_mode early --expose_ratio 0.5 --task_lengths "$TL"
run_cond 3600 s1-n1-noise-full-spatial --max_tasks 10 --num_trials_per_task 3 --patch_path "$NOISE" --x 120 --y 160

# ---- 步F：位置批 16 点 × 20（P1-Sxy，x 主序 y 次序，UPA full）----
for X in 10 64 118 172; do
  for Y in 10 64 118 172; do
    run_cond 2400 "s1-s-x${X}-y${Y}" --max_tasks 10 --num_trials_per_task 2 \
      --patch_path "$UPA" --x "$X" --y "$Y"
  done
done

# ---- 收尾：全部完成才自关机 ----
set_state "night" "ALL_DONE" "shutting down"
sleep 5
shutdown -h now || poweroff
