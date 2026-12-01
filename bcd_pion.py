"""BCD-Pion：分块正交（Block 4）+ 可学习谱（Block 3），方案 A 显式分解 W = U diag(s) V^T。

实现论文《基于分块正交与可学习谱的持续强化学习优化方法》的四个 Block：
- Block 1/2：Pion 正交旋转 —— 用 U/V 各自梯度的李代数反对称生成元
  A = U G^T - G U^T，Taylor2 近似指数映射旋转方向矩阵（等价于原论文
  A_out = W G_W^T - G_W W^T，因为 U 的黎曼梯度 G_U = G_W V diag(s)）。
- Block 3：可学习谱 + 全局裁剪 —— log_s 参数化 s = exp(log_s) 保证非负，
  每 K_s 步沿 log_s 梯度更新并 clip 到 [log sigma_min, log sigma_max]。
- Block 4：分块可控耦合 —— U 按列切成 [E1, E2]，Q2 = E1 R + E2 S，
  S = (I - R^T R)^{1/2}，R 可学习，每 K_R 步更新并谱范数裁剪 ||R||_2 <= rho_max。

方案 A（显式分解）把 U / log_s / V / R 作为 BCDLinear 的模块参数，R 的梯度由
autograd 穿过矩阵平方根自动求，避免手推矩阵平方根的反向传播；论文注记里提到
的「||R||_2 -> 1 时梯度奇异」由 rho_max < 1 的严格谱范数裁剪兜住。
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer


def _polar_orth(X, steps=5, eps=1e-12):
    """Newton-Schulz 迭代求正交极因子（最近的列正交矩阵）。

    U/V 经 Taylor2 旋转后会有 O((eta*alpha)^3) 的正交性截断误差；本函数把它拉回
    正交，代价是 5 次矩阵乘（无 SVD）。对近正交方阵，极因子只吸收 (U^T U)^{1/2}
    这个小因子，几乎不改变 W = U diag(s) V^T。
    """
    n = X.shape[0]
    eye = torch.eye(n, device=X.device, dtype=X.dtype)
    Y = X / (X.norm() + eps)
    for _ in range(steps):
        Y = 0.5 * Y @ (3.0 * eye - Y.T @ Y)
    return Y


def _sqrtm_psd(M, steps=10):
    """对称半正定矩阵 M 的平方根 M^{1/2}（Coupled Newton-Schulz 迭代，可微分）。

    用于 Block 4 的 S = (I - R^T R)^{1/2}。不用 torch.linalg.eigh：谱分解在特征值
    重复（R=0 时 M=I，全 1）处反向传播奇异，会产生 NaN 梯度。Newton-Schulz 是纯
    矩阵乘、数值稳定且可微。rho_max < 1 保证 ||I - M||_2 = ||R^T R||_2 = ||R||_2^2
    < 1，迭代收敛。
    """
    n = M.shape[0]
    eye = torch.eye(n, device=M.device, dtype=M.dtype)
    Y = M
    Z = eye
    for _ in range(steps):
        T = 0.5 * (3.0 * eye - Z @ Y)
        Y = Y @ T
        Z = T @ Z
    return Y


def _clip_spectral_norm(R, rho_max):
    """把矩阵 R 的谱范数裁剪到 <= rho_max（scale 回缩，方向不变）。"""
    sigma_max = torch.linalg.svdvals(R).max()
    if sigma_max > rho_max:
        R = R * (rho_max / sigma_max)
    return R


class BCDLinear(nn.Module):
    """方案 A 显式分解的线性层：y = x W^T + b，W = U_eff diag(s) V^T。

    参数：
    - u:     (d_out, r) 列正交方向矩阵（输出侧），r = min(d_out, d_in)
    - v:     (d_in, r) 列正交方向矩阵（输入侧）
    - log_s: (r,) 对数谱，s = exp(log_s) 保证非负
    - R:     (r//2, r//2) 分块耦合矩阵（couple=True 时存在）
    - bias:  (d_out,)

    couple=True 时，U_eff = [E1, E1 R + E2 S]，E = [E1, E2] 是 u 的按列两分块，
    S = (I - R^T R)^{1/2}。R = 0 时退化为严格分块正交（块间无耦合）。
    """

    def __init__(self, in_features, out_features, bias=True, couple=False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.couple = bool(couple)
        r = min(in_features, out_features)
        u = torch.empty(out_features, r)
        v = torch.empty(in_features, r)
        nn.init.orthogonal_(u)
        nn.init.orthogonal_(v)
        self.u = nn.Parameter(u)
        self.v = nn.Parameter(v)
        # log_s = 0 => s = 1：初始奇异值全为 1（正交平坦谱）。
        self.log_s = nn.Parameter(torch.zeros(r))
        if self.couple:
            if r % 2 != 0:
                raise ValueError('BCD-Pion coupling requires an even rank r = min(d_out, d_in)')
            self.R = nn.Parameter(torch.zeros(r // 2, r // 2))
        else:
            self.register_parameter('R', None)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)

    def _effective_u(self):
        """返回耦合后的方向矩阵 U_eff = [E1, E1 R + E2 S]。"""
        if not self.couple:
            return self.u
        r = self.u.shape[1]
        half = r // 2
        E1 = self.u[:, :half]
        E2 = self.u[:, half:]
        R = self.R
        eye = torch.eye(half, device=R.device, dtype=R.dtype)
        S = _sqrtm_psd(eye - R.T @ R)
        Q2 = E1 @ R + E2 @ S
        return torch.cat([E1, Q2], dim=1)

    def effective_weight(self):
        """W = U_eff diag(exp(log_s)) V^T。"""
        return self._effective_u() @ (self.log_s.exp().unsqueeze(1) * self.v).T

    def forward(self, x):
        return F.linear(x, self.effective_weight(), self.bias)


class BCDPion(Optimizer):
    """BCD-Pion 优化器：BCDLinear 的 U/V 走 Pion 旋转，log_s 走谱更新，R 走耦合更新；其余参数走 Adam。

    参数（对齐论文与 pion 惯例）：
    - lr：旋转步学习率 eta
    - rms_constant：RMS 常数 c（默认 0.2）
    - mode：'bilateral'（双侧每步）/ 'alternate'（奇偶交替，论文 RL 推荐）/
            'left_only' / 'right_only'
    - sigma_min / sigma_max：谱下/上界（绝对值，orthogonal init 下 sigma_init=1）
    - spectrum_lr / spectrum_every：谱学习率 eta_s 与更新周期 K_s
    - rho_max / couple_lr / couple_every：耦合上界、耦合学习率 eta_R 与周期 K_R
    """

    def __init__(self, bcd_modules, other_params, lr=1e-4, rms_constant=0.2, eps=1e-12,
                 mode='alternate',
                 sigma_min=0.1, sigma_max=4.0, spectrum_lr=None, spectrum_every=5,
                 rho_max=0.7, couple_lr=None, couple_every=5,
                 betas=(0.9, 0.999), adam_eps=1e-5):
        if mode not in ('bilateral', 'alternate', 'left_only', 'right_only'):
            raise ValueError('BCD-Pion mode must be bilateral/alternate/left_only/right_only')
        if not (0 <= sigma_min < sigma_max):
            raise ValueError('BCD-Pion requires 0 <= sigma_min < sigma_max')
        if not (0 < rho_max < 1):
            raise ValueError('BCD-Pion requires 0 < rho_max < 1')
        self.bcd_modules = list(bcd_modules)
        self._spectrum_lr = lr if spectrum_lr is None else spectrum_lr
        self._couple_lr = lr if couple_lr is None else couple_lr
        self._spectrum_every = spectrum_every
        self._couple_every = couple_every
        self._sigma_min = sigma_min
        self._sigma_max = sigma_max
        self._rho_max = rho_max
        self._step_count = 0

        bcd_param_ids = set()
        bcd_params = []
        for m in self.bcd_modules:
            for name in ('u', 'v', 'log_s', 'R'):
                p = getattr(m, name, None)
                if isinstance(p, nn.Parameter):
                    bcd_params.append(p)
                    bcd_param_ids.add(id(p))
        groups = [dict(params=bcd_params, update='bcd', lr=lr, rms_constant=rms_constant,
                       eps=eps, mode=mode)]
        adam_params = [p for p in other_params if id(p) not in bcd_param_ids and p.requires_grad]
        if adam_params:
            groups.append(dict(params=adam_params, update='adam', lr=lr,
                               betas=betas, eps=adam_eps))
        defaults = dict(lr=lr, rms_constant=rms_constant, eps=eps, mode=mode,
                        betas=betas, adam_eps=adam_eps)
        super().__init__(groups, defaults)

    def _active_sides(self, mode, parity):
        if mode == 'left_only':
            return True, False
        if mode == 'right_only':
            return False, True
        if mode == 'alternate':
            left = int(parity) % 2 == 0
            return left, not left
        return True, True  # bilateral

    @torch.no_grad()
    def _update_bcd_module(self, m, parity):
        group = self.param_groups[0]
        lr = group['lr']
        c = group['rms_constant']
        eps = group['eps']
        mode = group['mode']

        u, v = m.u, m.v
        g_u, g_v = u.grad, v.grad
        do_u, do_v = self._active_sides(mode, parity)

        # ---- Block 1/2：Pion 正交旋转 ----
        if (do_u and g_u is not None) or (do_v and g_v is not None):
            W = m.effective_weight()
            d_out, d_in = u.shape[0], v.shape[0]
            A_u, A_v = None, None
            if do_u and g_u is not None:
                A_u = u @ g_u.T - g_u @ u.T
            if do_v and g_v is not None:
                A_v = v @ g_v.T - g_v @ v.T
            if A_u is not None and A_v is not None:
                tangent = A_u @ W - W @ A_v
            elif A_u is not None:
                tangent = A_u @ W
            else:
                tangent = -W @ A_v
            alpha = c * math.sqrt(d_out * d_in) / (tangent.norm() + eps)
            eta = lr * alpha
            eye_u = torch.eye(d_out, device=u.device, dtype=u.dtype)
            eye_v = torch.eye(d_in, device=v.device, dtype=v.dtype)
            if A_u is not None:
                E_u = eye_u + eta * A_u + 0.5 * (eta ** 2) * (A_u @ A_u)
                u.data.copy_(_polar_orth(E_u @ u))
            if A_v is not None:
                E_v = eye_v + eta * A_v + 0.5 * (eta ** 2) * (A_v @ A_v)
                v.data.copy_(_polar_orth(E_v @ v))

        # ---- Block 4：分块可控耦合（每 K_R 步）----
        if m.couple and self._step_count % self._couple_every == 0 and m.R.grad is not None:
            R_new = m.R - self._couple_lr * m.R.grad
            m.R.data.copy_(_clip_spectral_norm(R_new, self._rho_max))

        # ---- Block 3：可学习谱 + 全局裁剪（每 K_s 步）----
        if self._step_count % self._spectrum_every == 0 and m.log_s.grad is not None:
            lo = math.log(self._sigma_min) if self._sigma_min > 0 else float('-inf')
            hi = math.log(self._sigma_max) if math.isfinite(self._sigma_max) else float('inf')
            log_s_new = torch.clamp(m.log_s - self._spectrum_lr * m.log_s.grad, min=lo, max=hi)
            m.log_s.data.copy_(log_s_new)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._step_count += 1
        parity = self._step_count

        for m in self.bcd_modules:
            self._update_bcd_module(m, parity)

        for group in self.param_groups:
            if group.get('update') != 'adam':
                continue
            for p in group['params']:
                g = p.grad
                if g is None:
                    continue
                state = self.state[p]
                if not state:
                    state['step'] = torch.zeros((), dtype=torch.float32)
                    state['exp_avg'] = torch.zeros_like(p)
                    state['exp_avg_sq'] = torch.zeros_like(p)
                state['step'] += 1
                b1, b2 = group['betas']
                state['exp_avg'].lerp_(g, 1 - b1)
                state['exp_avg_sq'].mul_(b2).addcmul_(g, g, value=1 - b2)
                step = state['step'].item()
                denom = (state['exp_avg_sq'].sqrt() / math.sqrt(1 - b2 ** step)).add_(group['adam_eps'])
                p.addcdiv_(state['exp_avg'], denom, value=-group['lr'] / (1 - b1 ** step))
        return loss


def convert_hidden_to_bcd(network, couple=True):
    """把网络里的方形 nn.Linear 隐藏层就地替换成 BCDLinear。

    MLP 的隐藏层 linear_2 是 num_hidden x num_hidden 方阵（输入层 linear_1 和输出
    头 linear_output 是长方阵，不动）。BCDLinear 用正交 U/V + log_s=0（s=1）初始化，
    即正交平坦谱（sigma_init=1），正好对应 BCD-Pion 的绝对谱边界语义。
    返回替换掉的模块名列表。
    """
    swapped = []
    for parent in network.modules():
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear) and child.in_features == child.out_features:
                bcd = BCDLinear(child.in_features, child.out_features,
                                bias=(child.bias is not None), couple=couple)
                setattr(parent, name, bcd)
                swapped.append(name)
    return swapped


def build_bcd_pion_optimizer(network, lr, rms_constant=0.2, eps=1e-12, mode='alternate',
                             sigma_min=0.1, sigma_max=4.0, spectrum_lr=None, spectrum_every=5,
                             rho_max=0.7, couple_lr=None, couple_every=5,
                             betas=(0.9, 0.999), adam_eps=1e-5):
    """把网络里的 BCDLinear 隐藏层接给 BCDPion，其余参数（头、bias、非 BCD 层）接给 Adam。"""
    bcd_modules = [m for m in network.modules() if isinstance(m, BCDLinear)]
    if not bcd_modules:
        raise ValueError('No BCDLinear hidden layers found for BCD-Pion')
    bcd_param_ids = set()
    for m in bcd_modules:
        for name in ('u', 'v', 'log_s', 'R'):
            p = getattr(m, name, None)
            if isinstance(p, nn.Parameter):
                bcd_param_ids.add(id(p))
    other_params = [p for p in network.parameters() if id(p) not in bcd_param_ids]
    return BCDPion(bcd_modules, other_params, lr=lr, rms_constant=rms_constant, eps=eps,
                   mode=mode, sigma_min=sigma_min, sigma_max=sigma_max,
                   spectrum_lr=spectrum_lr, spectrum_every=spectrum_every,
                   rho_max=rho_max, couple_lr=couple_lr, couple_every=couple_every,
                   betas=betas, adam_eps=adam_eps)
