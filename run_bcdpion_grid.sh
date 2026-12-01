#!/usr/bin/env bash
# BCD-Pion 分块正交可控耦合（Block 4）网格搜索。
# 扫 rho_max × couple_every(K_R) × couple_lr(η_R) = 3×2×2 = 12 config + R=0 对照 1 = 13 config
# × 3 seed = 39 run。
# Block 3 谱参数固定论文默认：sigma_min=0.2, sigma_max=2.5, K_s=5, η_s=0.1η。
# 固定：η=0.002、c=0.2、alternate 模式、orthogonal 隐藏层（BCDLinear 默认 σ_init=1）。
# 长序列 metaworld_sequence_set1（10 任务）× seed1/2/3。16 并行 × 2 线程，断点续跑（pkl 存在跳过）。
# 无 wandb（CSV 已全局关闭）。停止：先 kill 本脚本 bash，再 kill python。
set -u
PY="D:/anaconda/envs/parseval/python.exe"
PARALLEL=16
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export VECLIB_MAXIMUM_THREADS=2
export BLIS_NUM_THREADS=2

LR=0.002
ETA_S=0.0002            # 谱学习率 η_s = 0.1 * η
SMIN=0.2                # 谱下界（Block 3，固定论文默认）
SMAX=2.5                # 谱上界（Block 3，固定论文默认）
KS=5                    # 谱更新周期（Block 3，固定论文默认）

RHOS=(0.5 0.7 0.9)      # 耦合谱范数上界 rho_max
KRS=(5 10)              # 耦合更新周期 K_R
ETA_R_RATIOS=(0.05 0.1) # 耦合学习率 η_R = ratio * η
SEEDS=(1 2 3)
SAVE="results/bcdpion_grid"
mkdir -p "$SAVE/logs"

COMMON=(--env "metaworld_sequence_set1"
        --algorithm bcdpion --base_algorithm ppo_agent
        --device cpu --learning_rate "$LR"
        --bcd_sigma_min "$SMIN" --bcd_sigma_max "$SMAX"
        --bcd_spectrum_every "$KS" --bcd_spectrum_lr "$ETA_S"
        --rpo_alpha 0.0 --add_diag_layer False
        --plasticity_interval 0
        --eval_freq 25000 --task_eval_episodes 10 --save_freq 25000
        --log_interval_seconds 60
        --save_path "$SAVE")

total=0
count=0
for rho in "${RHOS[@]}"; do
  for kr in "${KRS[@]}"; do
    for ratio in "${ETA_R_RATIOS[@]}"; do
      eta_r=$(awk -v a="$LR" -v b="$ratio" 'BEGIN{printf "%.6f", a*b}')
      for seed in "${SEEDS[@]}"; do
        tag="bcdpion_rho${rho}_Kr${kr}_etaR${ratio}_seed${seed}"
        pkl="$SAVE/data_metaworld_sequence_set1_${tag}_0.pkl"
        [ -f "$pkl" ] && continue
        total=$((total+1))
        "$PY" main.py "${COMMON[@]}" \
              --bcd_couple True --bcd_rho_max "$rho" \
              --bcd_couple_every "$kr" --bcd_couple_lr "$eta_r" \
              --seed "$seed" --repeat_idx 0 --experiment_id "$tag" \
          > "$SAVE/logs/${tag}.log" 2>&1 &
        count=$((count+1))
        if [ $((count % PARALLEL)) -eq 0 ]; then
          wait
        fi
      done
    done
  done
done

# R=0 对照：严格分块正交（无耦合），即 Block 4 关闭。
for seed in "${SEEDS[@]}"; do
  tag="bcdpion_nocouple_seed${seed}"
  pkl="$SAVE/data_metaworld_sequence_set1_${tag}_0.pkl"
  [ -f "$pkl" ] && continue
  total=$((total+1))
  "$PY" main.py "${COMMON[@]}" \
        --bcd_couple False \
        --seed "$seed" --repeat_idx 0 --experiment_id "$tag" \
    > "$SAVE/logs/${tag}.log" 2>&1 &
  count=$((count+1))
  if [ $((count % PARALLEL)) -eq 0 ]; then
    wait
  fi
done
wait
echo "=== BCD-Pion 分块耦合网格跑完，共启动 $total 个 run ==="
