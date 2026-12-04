#!/usr/bin/env bash
# BCD-Pion kaiming_normal + right_only 全量网格：12 配置 × 3 set × 3 seed = 108 run
# 与 Excel(grid_BCD-Pion_kaiming.xlsx) 设置完全一致，仅 --bcd_mode 从 alternate 换成 right_only。
# 本地 CPU（parseval 环境），16 并行 × 2 线程。
# 停止：先 kill 本脚本 bash，再 kill python（波浪式脚本，直接 kill python 会继续 spawn）。
PY="/d/anaconda/envs/parseval/python.exe"
PARALLEL=16
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export VECLIB_MAXIMUM_THREADS=2
export BLIS_NUM_THREADS=2

# ---- 固定参数（Excel「固定设置」）----
INIT=kaiming_normal
MODE=right_only      # 右侧单独更新：只转 V（输入侧），U 固定正交
SMAX=2.5
RHO=0.7
KR=5
ETAR_RATIO=0.1
SAVE="results/bcdpion_kaiming_rightonly_grid"
mkdir -p "$SAVE/logs"

# ---- 12 配置（顺序 = Excel kaiming_normal 页，每 set 重复）----
# 字段：eta, sigma_min, K_s, eta_s比例, 耦合(1=开 0=关)
ETA=(   0.002 0.003 0.004 0.006 0.003 0.003 0.003 0.003 0.003 0.003 0.002 0.003 )
SMIN=(  0.2   0.2   0.2   0.2   0.2   0.2   0.2   0.2   0.1   0.4   0.2   0.2   )
KS=(    5     5     5     5     5     5     1     10    5     5     5     5     )
ETAS_R=(0.1   0.1   0.1   0.1   0.05  0.2   0.1   0.1   0.1   0.1   0.1   0.1  )
CPL=(   1     1     1     1     1     1     1     1     1     1     0     0     )

SETS=(set1 set2 set3)
SEEDS=(1 2 3)
NCFG=12

total=0
count=0
for st in "${SETS[@]}"; do
  for ((i=0; i<NCFG; i++)); do
    eta=${ETA[$i]}; smin=${SMIN[$i]}; ks=${KS[$i]}; etas_r=${ETAS_R[$i]}; cpl=${CPL[$i]}
    etas_val=$(awk -v a="$eta" -v b="$etas_r" 'BEGIN{printf "%.6f", a*b}')
    etar_val=$(awk -v a="$eta" -v b="$ETAR_RATIO" 'BEGIN{printf "%.6f", a*b}')
    env="metaworld_sequence_${st}"
    for seed in "${SEEDS[@]}"; do
      if (( cpl == 1 )); then
        tag="bcdpion_kaiming_rightonly_eta${eta}_smin${smin}_Ks${ks}_etasR${etas_r}_${st}_seed${seed}"
        COUPLE=(--bcd_couple True --bcd_rho_max "$RHO" --bcd_couple_every "$KR" --bcd_couple_lr "$etar_val")
      else
        tag="bcdpion_kaiming_rightonly_eta${eta}_nocouple_${st}_seed${seed}"
        COUPLE=(--bcd_couple False)
      fi
      total=$((total+1))
      "$PY" main.py --env "$env" --algorithm bcdpion --base_algorithm ppo_agent \
            --device cpu --learning_rate "$eta" \
            --bcd_init "$INIT" --bcd_mode "$MODE" \
            --bcd_sigma_min "$smin" --bcd_sigma_max "$SMAX" \
            --bcd_spectrum_every "$ks" --bcd_spectrum_lr "$etas_val" \
            "${COUPLE[@]}" \
            --rpo_alpha 0.0 --add_diag_layer False --plasticity_interval 0 \
            --eval_freq 25000 --task_eval_episodes 10 --save_freq 25000 \
            --log_interval_seconds 60 \
            --save_path "$SAVE" \
            --seed "$seed" --repeat_idx 0 --experiment_id "$tag" \
        > "$SAVE/logs/${tag}.log" 2>&1 &
      count=$((count+1))
      if [ $((count % PARALLEL)) -eq 0 ]; then
        wait
      fi
    done
  done
done
wait
echo "=== BCD-Pion kaiming right_only 全量跑完，共 $total run ==="
