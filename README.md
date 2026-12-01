# BCD-Pion

**分块正交（Block 4）+ 可学习谱（Block 3）** 的持续强化学习优化器，方案 A 显式分解
$W = U\,\mathrm{diag}(s)\,V^\top$。

对应论文《基于分块正交与可学习谱的持续强化学习优化方法》。核心思想：把方向（子空间旋转）
与幅度（奇异值谱）解耦——方向由 Pion 正交旋转驱动，谱在一个全局窗口 $[\sigma_{\min},\sigma_{\max}]$
内可学习地演化，同时把方向矩阵按列分块、用可控耦合 $R$ 在「共享/旧任务子空间」与「新任务自适应
子空间」之间开一个阀门。

## 四个 Block

| Block | 内容 | 更新周期 |
|---|---|---|
| 1/2 | Pion 正交旋转：$A = U G_U^\top - G_U U^\top$，Taylor2 近似指数映射旋转 $U/V$ | 每步（可 alternate 奇偶交替） |
| 3 | 可学习谱 + 全局裁剪：$s \leftarrow \mathrm{clip}(s - \eta_s\,g_s,\ \sigma_{\min},\ \sigma_{\max})$ | 每 $K_s$ 步 |
| 4 | 分块可控耦合：$Q_2 = E_1 R + E_2 S$，$S=(I-R^\top R)^{1/2}$，裁剪 $\|R\|_2 \le \rho_{\max}$ | 每 $K_R$ 步 |

## 核心文件

- `bcd_pion.py`：`BCDLinear`（方案 A 显式分解模块）+ `BCDPion`（优化器）+ `build_bcd_pion_optimizer` + `convert_hidden_to_bcd`
- `agent.py` / `main.py`：PPO 接线，`--algorithm bcdpion` 入口
- `run_bcdpion_grid.sh`：分块耦合网格搜索

## 关键参数

| 参数 | 含义 | 默认 | 论文建议 |
|---|---|---|---|
| `--bcd_mode` | 旋转模式 bilateral/alternate/left_only/right_only | `alternate` | RL 用 alternate |
| `--bcd_couple` | 是否启用分块耦合（Block 4） | `True` | |
| `--bcd_rho_max` | 耦合谱范数上界 $\rho_{\max}<1$ | `0.7` | $[0.5,0.9]$ |
| `--bcd_couple_lr` | 耦合学习率 $\eta_R$ | $=\eta$ | $\approx 0.1\eta$ |
| `--bcd_couple_every` | 耦合更新周期 $K_R$ | `5` | $\{5,10\}$ |
| `--bcd_sigma_min` / `--bcd_sigma_max` | 谱下/上界（绝对值，$\sigma_{\mathrm{init}}=1$） | `0.1` / `4.0` | $0.2\sigma_{\mathrm{init}}$ / $2.5\sigma_{\mathrm{init}}$ |
| `--bcd_spectrum_lr` | 谱学习率 $\eta_s$ | $=\eta$ | $\approx 0.1\eta$ |
| `--bcd_spectrum_every` | 谱更新周期 $K_s$ | `5` | $\{1,5,10\}$ |

## 运行

```bash
# 单 run 示例：分块耦合 + 可学习谱，set1 长序列，seed 1
python main.py --env metaworld_sequence_set1 --algorithm bcdpion --base_algorithm ppo_agent \
  --learning_rate 0.002 \
  --bcd_couple True --bcd_rho_max 0.7 --bcd_couple_every 5 --bcd_couple_lr 0.0002 \
  --bcd_sigma_min 0.2 --bcd_sigma_max 2.5 --bcd_spectrum_every 5 --bcd_spectrum_lr 0.0002 \
  --seed 1 --repeat_idx 0 --experiment_id bcdpion_demo \
  --device cpu --rpo_alpha 0.0 --add_diag_layer False --plasticity_interval 0 \
  --eval_freq 25000 --task_eval_episodes 10 --save_freq 25000 --save_path results/bcdpion_demo
```

网格搜索：`bash run_bcdpion_grid.sh`（ρmax×K_R×η_R = 12 config + R=0 对照 = 13 config × 3 seed = 39 run）。

## 环境

- Python + PyTorch + gymnasium
- MetaWorld（`envs/metaworld_env.py` / `envs/metaworld_env_sequences.py`）

## 实现要点

- `BCDLinear` 的 `log_s`（$s=\exp(\log_s)$）保证谱非负；`R=0` 时退化为严格分块正交。
- `S=(I-R^\top R)^{1/2}$ 用 **Coupled Newton-Schulz 迭代**（纯矩阵乘、可微分），避免 `eigh`
  在特征值重复处反向传播奇异。
- 旋转后 `U/V` 用 **Newton-Schulz 极分解** 重新正交化，消除 Taylor2 的 $O((\eta\alpha)^3)$ 截断漂移。
- `R` 的梯度由 autograd 穿过矩阵平方根自动求；`rho_max<1` 严格裁剪兜住 `||R||_2 \to 1` 的梯度奇异。
