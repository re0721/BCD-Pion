# BCD-Pion

当前训练主线为方案 A：显式因子分解 + 原方案 Taylor2 + RMS + BCD。方案 B 仅作推导，不接入训练。PPO 入口为 `--algorithm bcdpion`。

原始初始化恢复、平坦谱起点的耦合作用及 Taylor2 谱漂移推导见 [PLAN_A_REASSESSMENT.txt](PLAN_A_REASSESSMENT.txt)。

## 参数化与谱的含义

权重为 `W = U_eff diag(s) V^T`。`U`、`V` 初始列正交，后续由 Taylor2 旋转近似维护；将 `U=[E1,E2]` 分块后，

```
S = (I - R^T R)^(1/2)
U_eff = [E1, E1 R + E2 S]
```

在 U、V 列正交且 `R=0` 时，`s` 是 W 的奇异值。启用 R 耦合后，`s` 是可学习谱参数/幅度，真实奇异值还取决于耦合；Taylor2 的正交近似误差也会影响这种对应。这里讨论的是方案 A 的耦合分支。方案 B 在 SVD 投影时使用的是真实奇异值。

在基矩阵列正交、`||R||_2 <= rho_max < 1`、`sigma_min > 0` 时，有

```
sigma_min(W) >= min(s) * sqrt(1-rho_max)
sigma_max(W) <= max(s) * sqrt(1+rho_max)
```

例如在正交基下，`s=0.2`、`R=0.7I` 时，真实最小奇异值约为 `0.10954`。存在基矩阵漂移时，界中还应分别乘上 U、V 的最小/最大奇异值。实际诊断同时保留 s 和 W 的 SVD。

## 更新顺序

| 块 | 更新 | 调度 |
|---|---|---|
| 输出/输入方向 | Pion 生成元的 Taylor2 近似；默认奇数步右侧、偶数步左侧 | 每个优化器步 |
| 耦合 R | 当前损失梯度更新；保持 `||R||_2 <= rho_max` | 每 `couple_every` 步 |
| 幅度 s | 当前损失梯度更新；裁剪到 `[sigma_min, sigma_max]` | 每 `spectrum_every` 步 |
| 头、偏置和其他参数 | Adam | 每个优化器步 |

PPO 在方向更新后、R 更新前重新前向/反传；在 s 更新前再按当前方向和 R 重新求梯度。复用同一 minibatch，不重新采样环境轨迹。`bilateral` 模式的两侧方向共同使用该方向块起点的梯度。

方向生成元直接从因子参数梯度计算。对只通过 W 依赖因子的任务损失，`U grad_U^T-grad_U U^T = W grad_W^T-grad_W W^T`，V 侧符号与右乘旋转对应。该实现支持反传累积和 PPO 的梯度裁剪，不使用持久权重梯度钩子。

方向旋转保留 `E2=I+hA+0.5*h^2*A^2`，其中 `h=eta*alpha`。对矩形因子用矩阵作用计算同一多项式，不计算精确指数，也不增加重正交化或谱投影补偿。平方根沿用主平方根和 Sylvester 方程反传。

RMS 使用实际权重 W 的活动侧一阶切向量 D，而非因子自身的更新范数：

```
alpha = c * sqrt(d_out*d_in) / (||D||F + epsilon)
h = eta * alpha
RMS(h*D) ≈ eta*c
```

双侧模式 `D=A_out W+W A_in`；交替模式只使用当步的 `A_out W` 或 `W A_in`。学习率只乘一次。这里对齐的是方向块 `RMS(DeltaW/eta)` 的一阶近似，Taylor2 完整方向更新的实际 RMS 可以有高阶差异。R、s 的独立梯度步不在这个 RMS 等式内。

Taylor2 是二阶泰勒多项式。A 反对称使精确指数正交；截断后的 E2 满足 `E2^T E2=I+(hA)^4/4`，所以本实现不声称严格零正交误差。

## 接入与状态

- `convert_hidden_to_bcd` 沿用原始 BCD 初始化：重新随机正交初始化 U、V，`s=1`、`R=0`，不对已有权重做 SVD。转换保留偏置、device、dtype、训练模式及 requires_grad 标记；权重按上述规则重新初始化。
- 层选择恢复原代码规则：仅转换 `in_features == out_features` 的 Linear，不按层名排除输入层或输出头。因此矩形输入层、矩形输出头继续由 Adam 更新；若它们恰好为方形，也会转换为 BCD。偏置与卷积参数继续由 Adam 更新。
- `BCDLinear` 本身仍能表示矩形权重和奇数秩，但自动转换只选择方形权重；秩 1 没有第二个非空列块。
- 优化器创建时不修改参数；s 只在计划中的谱更新步执行裁剪。BCD 层的初始谱固定为 1，不受 `--init_gain` 影响；该选项仍作用于转换前的普通网络初始化。
- 调度步数、谱/耦合学习率、周期和界限都进入优化器 `state_dict`。谱与耦合学习率为独立绝对值，省略时均等于初始主学习率，不会自动乘 0.1。
- 单独调用 `step()` 使用已有梯度快照；需要顺序 BCD 时提供 `refresh`，PPO 已接入。标准 `closure` 也可用于步首计算损失。
- 可塑性记录覆盖 BCD 层的真实权重、特征和物理权重变化；常规日志的权重谱/范数/秩使用实际 W，梯度指标明确标注为因子坐标并附参数名。

## 运行

在 Python 3.11 环境中安装依赖。

```bash
python -m pip install -r requirements.txt
python main.py --env metaworld_sequence_set1 --algorithm bcdpion --base_algorithm ppo_agent \
  --learning_rate 0.002 --device cpu \
  --bcd_mode alternate --bcd_couple True --bcd_rho_max 0.7 \
  --bcd_couple_every 5 --bcd_couple_lr 0.0002 \
  --bcd_sigma_min 0.2 --bcd_sigma_max 2.5 \
  --bcd_spectrum_every 5 --bcd_spectrum_lr 0.0002 \
  --seed 1 --repeat_idx 0 --experiment_id bcdpion_demo \
  --rpo_alpha 0 --add_diag_layer False --plasticity_interval 25000 \
  --eval_freq 25000 --task_eval_episodes 10 --save_freq 25000 \
  --save_path results/bcdpion_demo
```

`run_bcdpion_grid.sh` 保留 13 组配置 × 3 个种子，Python 路径可通过 `PYTHON` 指定，每次执行全部运行项。

## 清理范围

移除了配置摘要与源码版本摘要字段、额外参数断言/拒绝规则、数值异常拦截、随机扰动 SVD 重试、Shampoo 回退与发散提前退出、W&B 自动离线降级、临时文件替换式写入和已有结果跳过。配置直接保存原文，记录直接写入目标目录；NaN/Infinity 保留在 Python JSON 中。MetaWorld/CARL 归一化观测不再截断到 `[-10,10]`，Atari 预处理不再额外裁剪像素值，评估随环境自然结束，旧 `atari_eval_max_steps` 字段不再施加上限。

谱裁剪、耦合约束、PPO 比率/价值目标裁剪，以及各算法公式中的 epsilon 仍按算法定义执行。

## 验证

```bash
python -m unittest discover -s tests -v
```

真实 MetaWorld 跨任务测试可运行 `PYTHONPATH=. python tests/metaworld_smoke.py`。

测试覆盖稠密 Taylor2 等价性、RMS 的物理权重尺度、梯度缩放不变性、当前耦合下的谱梯度、平方根及 R 的梯度、累积/清空梯度、坐标间重新求梯度、断点恢复、Adam 对照、模型转换、跨任务 PPO 与物理权重诊断。短程运行只能验证实现和训练路径；可塑性结论需要完整任务序列、多种子回报及特征诊断。

## MetaWorld 封装核对

`reset_obs_stats` 与 `change_when_solved` 是本仓库自定义序列封装的开关，不属于 MetaWorld 官方 API；两者默认均为 False。Running mean/variance/count 的公式与 Gymnasium RunningMeanStd 对照验证。

重置 straight 统计时同步重置 count；change_when_solved 调用已有判定函数并在新任务清空历史。保留原判定函数阈值 0.799 和连续五次评估的规则。此前注释写 90%，与原判定函数冲突，不能把 90% 当成官方要求。

官方源码：
- https://github.com/Farama-Foundation/Metaworld/blob/main/metaworld/wrappers.py
- https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/wrappers/utils.py
