"""Pion ablation: bilateral rotations + consistent updates, without momentum.

Implements Eq. (1), (4)-(5) and the bilateral branch of Algorithm 1 of
https://arxiv.org/abs/2605.12492. This is NOT the full author optimizer:
both rotation generators use the current gradient, and both sides act on
every step. Non-hidden parameters keep ordinary PPO Adam.

Taylor2 is the paper's practical exponential approximation, not an exact
orthogonal map. ``exact`` uses torch.matrix_exp as a more expensive reference;
``cayley`` solves the half-step Cayley map with the same first-order scale.
``polar_express`` computes polar(I + scaled_skew) on each side as an
additional approximate map using five fixed Polar Express iterations.
"""

import math

import torch
from torch import nn
from torch.optim import Optimizer

from pion_polar import polar_express_action


PION_UPDATE_MODES = ('bilateral', 'left_only', 'right_only', 'alternate', 'bilateral_no_norm')
PION_GRAD_PREPROCESS = ('none', 'adam', 'adamw', 'muon', 'muon_ns', 'adagrad', 'shampoo')
PION_NORM_MODES = ('absolute', 'relative')
PION_SPECTRUM_MODES = ('fixed', 'learnable', 'learnable_noclip')


def _preprocess_grad(g, mode, state, step, betas, eps, shampoo_update_freq=100):
    """Preprocess a flattened gradient before it enters the Pion rotation.

    ``none`` returns the raw gradient (the original Pion). ``adam`` applies
    bias-corrected Adam normalization m_hat / sqrt(v_hat): per-element adaptive
    scaling plus momentum, on the 2-D optimizer-state buffers. ``muon``
    orthogonalizes the gradient to U V^T via a reduced SVD, discarding the
    singular-value spectrum and keeping only the orthogonal direction. Both
    leave the Pion bilinear rotation and its RMS normalization untouched.
    """
    if mode == 'none':
        return g
    if mode in ('adam', 'adamw'):
        first, second = state['exp_avg'], state['exp_avg_sq']
        first.lerp_(g, 1 - betas[0])
        second.mul_(betas[1]).addcmul_(g, g, value=1 - betas[1])
        bias1 = 1 - betas[0] ** step
        bias2 = 1 - betas[1] ** step
        return (first / bias1) / (second.sqrt() / math.sqrt(bias2) + eps)
    if mode == 'muon':
        u, _, vh = torch.linalg.svd(g, full_matrices=False)
        return u @ vh
    if mode == 'muon_ns':
        return _newton_schulz_orth(g)
    if mode == 'adagrad':
        state['grad_sq_sum'].add_(g * g)
        return g / (state['grad_sq_sum'].sqrt() + eps)
    if mode == 'shampoo':
        state['precond_L'].add_(g @ g.T)
        state['precond_R'].add_(g.T @ g)
        # Shampoo 原文的延迟更新：preconditioner 每步累积，但逆四次根
        # L^{-1/4}/R^{-1/4} 只每隔 shampoo_update_freq 步重算一次并缓存，其余步复用。
        # 避免每步 O(n^3) 的 eigh——这正是 16 并行下把 CPU 浮点单元拉满、触发功耗墙的元凶。
        if 'inv_L' not in state or step % shampoo_update_freq == 0:
            state['inv_L'] = _inv_quarter_power(state['precond_L'])
            state['inv_R'] = _inv_quarter_power(state['precond_R'])
        return state['inv_L'] @ g @ state['inv_R']
    raise ValueError('Unknown gradient preprocessing mode: ' + repr(mode))


def _newton_schulz_orth(g, steps=5, eps=1e-7):
    """Newton-Schulz 迭代逼近正交极因子 U V^T（Muon 论文 zeropower_via_newtonschulz5）。

    用五次 quintic Newton-Schulz 迭代替代 SVD 正交化，系数 (3.4445, -4.7750, 2.0315)
    是 Muon 论文优化过、最大化零点斜率的 quintic 系数。tall 矩阵（行 > 列）先转置，
    使 Gram 矩阵 X @ X.T 落在较小的一维；迭代后转置回来。注意这是"近似正交化"：
    5 步后奇异值收敛到约 [0.68, 1.13] 而非精确 1，是 Muon 用速度换精度的有意取舍。
    """
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = g
    transposed = g.size(0) > g.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


def _power_iteration_max_eig(A, steps=20):
    """幂迭代估计对称正定矩阵 A 的最大特征值（谱半径）。

    Practical 32-bit Shampoo 用它估 lambda_max 做数值阻尼缩放；结果只需数量级
    正确（pion 后面的 RMS 归一化会吸收绝对尺度），20 步足以稳定收敛。用确定性
    ones 初始向量，避免给训练引入随机性。
    """
    n = A.shape[0]
    v = torch.ones(n, 1, device=A.device, dtype=A.dtype)
    v = v / math.sqrt(n)
    for _ in range(steps):
        v = A @ v
        v = v / (v.norm() + 1e-12)
    return (v.T @ (A @ v)).squeeze()


def _schur_newton_inv4th(A, eps, num_iters, error_tolerance):
    """float64 Schur-Newton 迭代，带早停保护。

    gaussian 小初始化下 PPO 偶发梯度爆炸，precond 累积极端值，float32 的矩阵乘
    迭代会溢出成 NaN（条件数超过 float32 可表示范围）。float64 下条件数 1e12 仍
    稳定；误差不降反升（超 1.2 倍）时提前终止，对齐 Distributed Shampoo 的保护。
    """
    A64 = A.to(torch.float64)
    n = A64.shape[0]
    eye = torch.eye(n, device=A64.device, dtype=A64.dtype)
    lam_max = _power_iteration_max_eig(A64).clamp(min=eps)
    scale = lam_max * (1.0 + eps)
    M = (A64 + lam_max * eps * eye) / scale
    X = eye
    Mk = M
    prev_err = float('inf')
    for _ in range(num_iters):
        T = (5.0 * eye - Mk) / 4.0
        X = X @ T
        Mk = (T @ T) @ (T @ T) @ Mk
        err = (Mk - eye).abs().max().item()
        if err < error_tolerance:
            break
        if err >= prev_err * 1.2:
            break
        prev_err = err
    return (X * (scale ** -0.25)).to(A.dtype)


def _inv_quarter_power(A, eps=1e-6, num_iters=100, error_tolerance=1e-6):
    """A^{-1/4}：主路径 Schur-Newton（float64），发散时 fallback eigh 兜底。"""
    try:
        result = _schur_newton_inv4th(A, eps, num_iters, error_tolerance)
        if torch.isnan(result).any() or torch.isinf(result).any():
            raise ValueError('Schur-Newton diverged to NaN/inf')
        return result
    except Exception:
        n = A.shape[0]
        eye = torch.eye(n, device=A.device, dtype=A.dtype)
        eigvals, eigvecs = torch.linalg.eigh(A + eps * eye)
        eigvals = eigvals.clamp(min=eps)
        return eigvecs @ torch.diag(eigvals ** -0.25) @ eigvecs.T


def _active_sides(mode, parity):
    """Return which rotation sides act this step, matching Algorithm 1.

    ``bilateral`` / ``bilateral_no_norm`` act on both sides every step.
    ``left_only`` / ``right_only`` act on a single side every step.
    ``alternate`` acts left on even steps and right on odd steps (the paper's
    alternate branch), so its per-step cost equals a one-sided update.
    """
    if mode == 'left_only':
        return True, False
    if mode == 'right_only':
        return False, True
    if mode == 'alternate':
        left = int(parity) % 2 == 0
        return left, not left
    return True, True


def _validate(lr, rms_constant, exponential, eps):
    if not math.isfinite(lr) or lr < 0:
        raise ValueError('Pion learning rate must be finite and non-negative')
    if not math.isfinite(rms_constant) or rms_constant <= 0:
        raise ValueError('Pion rms_constant must be finite and positive')
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError('Pion eps must be finite and positive')
    if exponential not in ('taylor2', 'taylor4', 'exact', 'cayley', 'polar_express'):
        raise ValueError('Pion exponential must be taylor2, taylor4, exact, cayley or polar_express')


def _cayley_action(w, g, eta, x, *, left):
    """Apply C(eta A) = (I-eta A/2)^-1 (I+eta A/2) to x.

    The half factor matches exp(eta A) through second order. In a strongly
    rectangular layer, A has rank at most twice the smaller dimension. Use
    an orthonormal basis of [W,G] (or their transposes) and solve there,
    without allocating a square matrix in the larger dimension. This is an
    exact algebraic reduction of the same Cayley transform, not truncation.
    """
    rows, columns = w.shape
    dimension, other = (rows, columns) if left else (columns, rows)
    if dimension <= 2 * other:
        product = w @ g.T if left else g.T @ w
        b = eta * (product - product.T)
        system = torch.eye(dimension, dtype=w.dtype, device=w.device) - 0.5 * b
        # C(B)-I = solve(I-B/2, B), applied without subtracting two
        # nearly identical identity matrices at small learning rates.
        if left:
            return x + torch.linalg.solve(system, b @ x)
        return x + torch.linalg.solve(system.T, (x @ b).T).T

    z = torch.cat((w, g), dim=1) if left else torch.cat((w.T, g.T), dim=1)
    q, _ = torch.linalg.qr(z, mode='reduced')
    # Project the ORIGINAL W/G, rather than reusing the separate R blocks.
    # For dependent columns, QR roundoff can break G = k W in those blocks
    # and manufacture a generator that RMS normalization would amplify.
    if left:
        qw, qg = q.T @ w, q.T @ g
        product = qw @ qg.T
    else:
        wq, gq = w @ q, g @ q
        product = gq.T @ wq
    b = eta * (product - product.T)
    identity = torch.eye(b.shape[0], dtype=w.dtype, device=w.device)
    delta = torch.linalg.solve(identity - 0.5 * b, b)
    if left:
        return x + q @ (delta @ (q.T @ x))
    return x + ((x @ q) @ delta) @ q.T


def _angular_eta(norm_mode, lr, rms_constant, rho, radius, numel, tangent, eps):
    """Return the scalar step eta that sets the target update size.

    ``absolute`` (original Pion) targets an absolute displacement Frobenius
    norm ``lr * rms_constant * sqrt(numel)``. ``relative`` (HP-Pion) targets a
    displacement norm ``lr * rho * radius``, i.e. the relative update
    ``||Delta W||_F / ||W_0||_F`` equals ``lr * rho``.
    """
    if norm_mode == 'relative':
        if radius is None:
            raise ValueError('relative normalization requires a radius')
        return lr * rho * radius / (tangent.norm() + eps)
    return lr * rms_constant * math.sqrt(numel) / (tangent.norm() + eps)


@torch.no_grad()
def pion_matrix_update(weight, gradient, lr, rms_constant=0.2,
                       exponential='taylor2', eps=1e-12, mode='bilateral', parity=None,
                       norm_mode='absolute', rho=1.0, radius=None):
    """Return the Pion update of a real 2-D matrix, without mutation.

The single scalar alpha normalizes the first-order displacement on the active
side(s); its target RMS is lr * rms_constant. ``bilateral`` (the paper's
consistent update) uses both sides with the COMBINED displacement; the one-sided
and alternate modes use the single active side's displacement; ``bilateral_no_norm``
drops the normalization entirely and uses a fixed step of ``lr``. For rectangular
Taylor updates, apply the larger generator by associativity, avoiding a quadratic
allocation/cubic product in the large dimension.
"""
    _validate(lr, rms_constant, exponential, eps)
    if mode not in PION_UPDATE_MODES:
        raise ValueError('Pion update mode must be one of ' + ', '.join(PION_UPDATE_MODES))
    if norm_mode not in PION_NORM_MODES:
        raise ValueError('Pion norm_mode must be one of ' + ', '.join(PION_NORM_MODES))
    if norm_mode == 'relative' and (rho is None or not math.isfinite(rho) or rho <= 0):
        raise ValueError('Pion relative norm requires a finite positive rho')
    if mode == 'alternate' and parity is None:
        raise ValueError('Pion alternate mode requires a step parity')
    if mode != 'bilateral' and exponential != 'taylor2':
        raise ValueError('Pion one-sided, alternate and no-norm modes require taylor2')
    if weight.ndim != 2 or weight.shape != gradient.shape or not weight.numel():
        raise ValueError('Pion requires nonempty weight/gradient matrices of equal shape')
    if not weight.is_floating_point() or not gradient.is_floating_point():
        raise ValueError('Pion requires real floating-point weights and gradients')
    if gradient.is_sparse:
        raise RuntimeError('Pion does not support sparse gradients')
    if lr == 0:
        return weight.clone()
    # Float64 reference stays float64; low precision models compute rotations
    # in float32. The returned dtype always matches the parameter.
    dtype = torch.float64 if weight.dtype == torch.float64 else torch.float32
    w, g = weight.to(dtype=dtype), gradient.to(dtype=dtype)
    rows, columns = w.shape
    do_left, do_right = _active_sides(mode, parity)

    if exponential == 'exact':
        wg = w @ g.T
        wt_g = w.T @ g
        a_out = wg - wg.T
        a_in = wt_g.T - wt_g
        tangent = a_out @ w + w @ a_in
        eta = _angular_eta(norm_mode, lr, rms_constant, rho, radius, w.numel(), tangent, eps)
        result = torch.matrix_exp(eta * a_out) @ w @ torch.matrix_exp(eta * a_in)
    else:
        # A_out = W G^T - G W^T; A_in = G^T W - W^T G.
        # Materialize only the small direction for strongly rectangular W.
        if rows <= 2 * columns:
            wg = w @ g.T
            a_out = wg - wg.T

            def left(x):
                return a_out @ x
        else:
            def left(x):
                return w @ (g.T @ x) - g @ (w.T @ x)

        if columns <= 2 * rows:
            wt_g = w.T @ g
            a_in = wt_g.T - wt_g

            def right(x):
                return x @ a_in
        else:
            def right(x):
                return (x @ g.T) @ w - (x @ w.T) @ g

        out_w = left(w) if do_left else None
        w_in = right(w) if do_right else None
        if mode == 'bilateral_no_norm':
            # No scale-consistent normalization: a fixed step, no RMS target.
            eta = torch.tensor(lr, dtype=dtype, device=w.device)
        else:
            if do_left and do_right:
                tangent = out_w + w_in
            elif do_left:
                tangent = out_w
            else:
                tangent = w_in
            eta = _angular_eta(norm_mode, lr, rms_constant, rho, radius, w.numel(), tangent, eps)
        # Freeze generators at old W/G, while including the cross term:
        # E_out W E_in, NOT E_out W + W E_in - W. One-sided/alternate modes
        # apply only the active side; bilateral_no_norm keeps the fixed eta.
        if exponential == 'cayley':
            # An exactly zero tangent must remain a no-op even if a reduced
            # QR basis has floating-point reconstruction noise. No arbitrary
            # small-gradient threshold or CPU/GPU synchronization is needed.
            eta = torch.where((out_w + w_in).norm() == 0, torch.zeros_like(eta), eta)
            left_updated = _cayley_action(w, g, eta, w, left=True)
            result = _cayley_action(w, g, eta, left_updated, left=False)
        elif exponential == 'polar_express':
            stationary = (out_w + w_in).norm() == 0
            eta = torch.where(stationary, torch.zeros_like(eta), eta)
            left_updated = polar_express_action(w, g, eta, w, left=True)
            result = polar_express_action(w, g, eta, left_updated, left=False)
            # Five fixed iterations need not map the identity to itself.
            # A strictly zero tangent must not change the parameter at all.
            result = torch.where(stationary, w, result)
        else:
            if exponential == 'taylor4':
                # Degree-4 Taylor expansion of exp(eta*A) on each active side.
                # left(x) = A_out @ x, right(x) = x @ A_in, so recursive calls
                # yield A^k @ w / w @ A^k.
                left_updated = (w + eta * out_w
                                + 0.5 * eta.square() * left(out_w)
                                + (eta ** 3) / 6 * left(left(out_w))
                                + (eta ** 4) / 24 * left(left(left(out_w)))) if do_left else w
                if do_right:
                    right_first = right(left_updated)
                    result = (left_updated + eta * right_first
                              + 0.5 * eta.square() * right(right_first)
                              + (eta ** 3) / 6 * right(right(right_first))
                              + (eta ** 4) / 24 * right(right(right(right_first))))
                else:
                    result = left_updated
            else:  # taylor2
                left_updated = w + eta * out_w + 0.5 * eta.square() * left(out_w) if do_left else w
                if do_right:
                    right_first = right(left_updated)
                    result = left_updated + eta * right_first + 0.5 * eta.square() * right(right_first)
                else:
                    result = left_updated
    return result.to(dtype=weight.dtype)


def pion_named_weights(network):
    """Select unique hidden Linear/Conv2d weights by their structural roles.

    A convolution is treated as (out_channels, in_channels * kh * kw).
    This preserves the flattened kernel spectrum, not the full convolution
    operator's spectrum. Policy and value output matrices always use Adam,
    independently of action count, network width, or parameter dimensions.
    """
    output_ids = set()
    for name in ('actor_mean', 'critic'):
        head = getattr(network, name, None)
        output = getattr(head, 'linear_output', None)
        if not isinstance(output, nn.Linear):
            raise ValueError(f'Pion requires an explicit {name}.linear_output head')
        output_ids.add(id(output.weight))
    result, seen = [], set()
    for name, module in network.named_modules():
        if not isinstance(module, (nn.Linear, nn.Conv2d)):
            continue
        parameter = module.weight
        if not parameter.requires_grad or id(parameter) in output_ids | seen:
            continue
        result.append((f'{name}.weight', parameter))
        seen.add(id(parameter))
    return result


class Pion(Optimizer):
    """Single optimizer with explicit ``update='pion'`` / ``'adam'`` groups.

    Only Adam groups allocate first/second moment buffers. Pion groups keep a
    step counter for checkpoint/diagnostic compatibility, no momentum state.
    Learning-rate scheduling and state_dict use the standard PyTorch interface.
    """

    def __init__(self, params, lr=1e-4, rms_constant=0.2,
                 exponential='taylor2', eps=1e-12, betas=(0.9, 0.999), adam_eps=1e-5,
                 mode='bilateral', grad_preprocess='none', weight_decay=0.0,
                 shampoo_update_freq=100, norm_mode='absolute', rho=1.0,
                 spectral_clip_alpha=0.0, spectral_clip_every=50000,
                 spectral_clip_lr=None, spectrum_mode='fixed',
                 sigma_min=0.0, sigma_max=1.0):
        _validate(lr, rms_constant, exponential, eps)
        if mode not in PION_UPDATE_MODES:
            raise ValueError('Pion update mode must be one of ' + ', '.join(PION_UPDATE_MODES))
        if norm_mode not in PION_NORM_MODES:
            raise ValueError('Pion norm_mode must be one of ' + ', '.join(PION_NORM_MODES))
        if norm_mode == 'relative' and (not math.isfinite(rho) or rho <= 0):
            raise ValueError('Pion relative norm requires a finite positive rho')
        if not isinstance(shampoo_update_freq, int) or shampoo_update_freq < 1:
            raise ValueError('Pion shampoo_update_freq must be a positive integer')
        if spectrum_mode not in PION_SPECTRUM_MODES:
            raise ValueError('Pion spectrum_mode must be one of ' + ', '.join(PION_SPECTRUM_MODES))
        if spectrum_mode != 'fixed' and spectral_clip_alpha > 0:
            raise ValueError('Pion spectrum_mode and spectral_clip_alpha are mutually exclusive')
        if spectrum_mode == 'learnable' and not (0 <= sigma_min < sigma_max < float('inf')):
            raise ValueError('Pion learnable spectrum requires 0 <= sigma_min < sigma_max')
        defaults = dict(lr=lr, rms_constant=rms_constant, exponential=exponential,
                        eps=eps, betas=betas, adam_eps=adam_eps, update='pion', mode=mode,
                        grad_preprocess=grad_preprocess, weight_decay=weight_decay,
                        shampoo_update_freq=shampoo_update_freq, norm_mode=norm_mode, rho=rho,
                        spectral_clip_alpha=spectral_clip_alpha,
                        spectral_clip_every=spectral_clip_every)
        super().__init__(params, defaults)
        self._pion_update_count = 0
        self._spectral_clip_alpha = spectral_clip_alpha
        self._spectral_clip_every = spectral_clip_every
        self._spectral_clip_lr = spectral_clip_lr
        self._spectrum_mode = spectrum_mode
        self._sigma_min = sigma_min
        self._sigma_max = sigma_max
        for group in self.param_groups:
            _validate(group['lr'], group['rms_constant'], group['exponential'], group['eps'])
            if group['update'] not in ('pion', 'adam'):
                raise ValueError('Pion parameter group update must be pion or adam')
            if group['mode'] not in PION_UPDATE_MODES:
                raise ValueError('Pion parameter group mode must be one of ' + ', '.join(PION_UPDATE_MODES))
            if group['grad_preprocess'] not in PION_GRAD_PREPROCESS:
                raise ValueError('Pion gradient preprocess must be one of ' + ', '.join(PION_GRAD_PREPROCESS))
            if group['norm_mode'] not in PION_NORM_MODES:
                raise ValueError('Pion parameter group norm_mode must be one of ' + ', '.join(PION_NORM_MODES))
            if len(group['betas']) != 2 or any(not 0 <= b < 1 for b in group['betas']):
                raise ValueError('Adam betas must be in [0, 1)')
            if not math.isfinite(group['adam_eps']) or group['adam_eps'] <= 0:
                raise ValueError('Adam eps must be finite and positive')
            if not math.isfinite(group['weight_decay']) or group['weight_decay'] < 0:
                raise ValueError('Pion weight_decay must be finite and non-negative')
            for parameter in group['params']:
                if not parameter.is_floating_point():
                    raise ValueError('Pion requires real floating-point parameters')
                if group['update'] == 'pion' and (parameter.ndim < 2 or not parameter.numel()):
                    raise ValueError('Pion groups require nonempty matrix or convolution parameters')

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._pion_update_count += 1
        parity = self._pion_update_count
        for group in self.param_groups:
            for parameter in group['params']:
                gradient = parameter.grad
                if gradient is None:
                    continue
                if gradient.is_sparse:
                    raise RuntimeError('Pion does not support sparse gradients')
                state = self.state[parameter]
                if not state:
                    state['step'] = torch.zeros((), dtype=torch.float32)
                    if group['update'] == 'pion' and (self._spectral_clip_alpha > 0 or self._spectrum_mode != 'fixed'):
                        flat0 = parameter.reshape(parameter.shape[0], -1).detach()
                        _, s0, _ = torch.linalg.svd(flat0, full_matrices=False)
                        state['lambda_init'] = s0.clone()
                    if group['update'] == 'adam':
                        state['exp_avg'] = torch.zeros_like(parameter)
                        state['exp_avg_sq'] = torch.zeros_like(parameter)
                    elif group['grad_preprocess'] in ('adam', 'adamw'):
                        flat = parameter.reshape(parameter.shape[0], -1)
                        state['exp_avg'] = torch.zeros_like(flat)
                        state['exp_avg_sq'] = torch.zeros_like(flat)
                    elif group['grad_preprocess'] == 'adagrad':
                        flat = parameter.reshape(parameter.shape[0], -1)
                        state['grad_sq_sum'] = torch.zeros_like(flat)
                    elif group['grad_preprocess'] == 'shampoo':
                        rows = parameter.shape[0]
                        cols = parameter.numel() // rows
                        state['precond_L'] = torch.zeros(rows, rows, device=parameter.device, dtype=parameter.dtype)
                        state['precond_R'] = torch.zeros(cols, cols, device=parameter.device, dtype=parameter.dtype)
                state['step'].add_(1)
                if group['update'] == 'pion':
                    flat_weight = parameter.reshape(parameter.shape[0], -1)
                    flat_gradient = gradient.reshape(parameter.shape[0], -1)
                    if group['norm_mode'] == 'relative' and 'radius' not in state:
                        state['radius'] = flat_weight.norm()
                    flat_gradient = _preprocess_grad(
                        flat_gradient, group['grad_preprocess'], state,
                        state['step'].item(), group['betas'], group['adam_eps'],
                        group['shampoo_update_freq'],
                    )
                    new_weight = pion_matrix_update(
                        flat_weight, flat_gradient, group['lr'],
                        group['rms_constant'], group['exponential'], group['eps'],
                        group['mode'], parity,
                        norm_mode=group['norm_mode'], rho=group['rho'],
                        radius=state.get('radius'),
                    )
                    if group['grad_preprocess'] == 'adamw' and group['weight_decay'] > 0:
                        new_weight = new_weight * (1 - group['lr'] * group['weight_decay'])
                    parameter.copy_(new_weight.reshape_as(parameter))
                else:
                    beta1, beta2 = group['betas']
                    first, second = state['exp_avg'], state['exp_avg_sq']
                    first.lerp_(gradient, 1 - beta1)
                    second.mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
                    step = state['step'].item()
                    denominator = (second.sqrt() / math.sqrt(1 - beta2 ** step)).add_(group['adam_eps'])
                    parameter.addcdiv_(first, denominator, value=-group['lr'] / (1 - beta1 ** step))
        if self._spectral_clip_alpha > 0 and self._spectral_clip_every > 0:
            if self._pion_update_count % self._spectral_clip_every == 0:
                self._apply_spectral_clip(do_update=True)
        if self._spectrum_mode != 'fixed' and self._spectral_clip_every > 0:
            if self._pion_update_count % self._spectral_clip_every == 0:
                self._apply_learnable_spectrum()
        return loss

    @torch.no_grad()
    def _apply_spectral_clip(self, do_update):
        """(可选)先一步梯度下降真正更新谱，再 clip 到 [(1-alpha)*lambda_init, (1+alpha)*lambda_init]。

        do_update=True 用于周期性「先真正更新谱、再裁剪」；False 只裁剪（最终裁剪用）。
        梯度下降步长与 pion 的 lr 共用（group['lr']）。
        """
        for group in self.param_groups:
            if group['update'] != 'pion':
                continue
            lr = group['lr'] if self._spectral_clip_lr is None else self._spectral_clip_lr
            for parameter in group['params']:
                state = self.state[parameter]
                if 'lambda_init' not in state:
                    continue
                if do_update:
                    gradient = parameter.grad
                    if gradient is not None:
                        # Adam 更新（谱更新这一步用 Adam 代替 SGD）
                        if 'spec_m' not in state:
                            state['spec_m'] = torch.zeros_like(parameter)
                            state['spec_v'] = torch.zeros_like(parameter)
                            state['spec_step'] = 0
                        state['spec_step'] += 1
                        step = state['spec_step']
                        beta1, beta2 = 0.9, 0.999
                        m = state['spec_m']
                        v = state['spec_v']
                        m.mul_(beta1).add_(gradient, alpha=1 - beta1)
                        v.mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
                        m_hat = m / (1 - beta1 ** step)
                        v_hat = v / (1 - beta2 ** step)
                        parameter.addcdiv_(m_hat, v_hat.sqrt().add_(1e-8), value=-lr)
                flat = parameter.reshape(parameter.shape[0], -1)
                u, s, vh = torch.linalg.svd(flat, full_matrices=False)
                lower = (1.0 - self._spectral_clip_alpha) * state['lambda_init']
                upper = (1.0 + self._spectral_clip_alpha) * state['lambda_init']
                s_clip = torch.clamp(s, min=lower, max=upper)
                parameter.copy_(((u * s_clip) @ vh).reshape_as(parameter))

    @torch.no_grad()
    def _apply_learnable_spectrum(self):
        """BCD-Pion Block 3（方案 B 原位）：只沿奇异值方向做一步谱更新，再全局裁剪。

        每个 pion 参数做一次 SVD  W = U diag(s) V^T，用链式法则的精确谱梯度
        g_s = diag(U^T G V)（V = vh^T）对奇异值 s 做一步梯度下降
        s <- s - eta_s * g_s，然后裁剪到全局 [sigma_min, sigma_max]，再重构
        W <- U diag(s) V^T。方向 U/V 固定不动（由 Block 1/2 的 Pion 旋转负责），
        谱的"可塑性窗口"由上下界控制：下界 sigma_min > 0 阻止有效秩坍缩（保可塑性），
        上界 sigma_max 阻止前向激活/梯度范数爆炸（保稳定性）。
        learnable_noclip 跳过裁剪（等价 sigma_min=0, sigma_max=+inf）。

        注意：U/V 取自本步旋转后 W 的 SVD，梯度用本步原始 G（与论文 Algorithm 1
        一致——G 每步只采样一次，四个 Block 复用）。谱步长复用 pion_clip_lr（eta_s）。
        """
        for group in self.param_groups:
            if group['update'] != 'pion':
                continue
            eta_s = group['lr'] if self._spectral_clip_lr is None else self._spectral_clip_lr
            do_clip = self._spectrum_mode == 'learnable'
            for parameter in group['params']:
                if 'lambda_init' not in self.state[parameter]:
                    continue
                flat_w = parameter.reshape(parameter.shape[0], -1)
                u, s, vh = torch.linalg.svd(flat_w, full_matrices=False)
                gradient = parameter.grad
                if gradient is not None:
                    flat_g = gradient.reshape(parameter.shape[0], -1)
                    # g_s = diag(U^T G V)，其中 V = vh^T。
                    g_s = torch.diag(u.T @ flat_g @ vh.T)
                    s = s - eta_s * g_s
                if do_clip:
                    s = torch.clamp(s, min=self._sigma_min, max=self._sigma_max)
                parameter.copy_(((u * s) @ vh).reshape_as(parameter))

    def final_spectral_clip(self):
        """训练结束后对隐藏层权重做一次最终谱裁剪（只裁剪，不更新）。"""
        if self._spectral_clip_alpha > 0:
            self._apply_spectral_clip(do_update=False)

    def state_dict(self):
        state = super().state_dict()
        state['pion_update_count'] = self._pion_update_count
        return state

    def load_state_dict(self, state_dict):
        self._pion_update_count = state_dict.pop('pion_update_count', 0)
        super().load_state_dict(state_dict)


def build_pion_optimizer(network, lr, head_lr=None, spectral_clip_lr=None, rms_constant=0.2,
                         exponential='taylor2', eps=1e-12, adam_eps=1e-5, betas=(0.9, 0.999), mode='bilateral',
                         grad_preprocess='none', weight_decay=0.0, shampoo_update_freq=100,
                         norm_mode='absolute', rho=1.0, spectral_clip_alpha=0.0,
                         spectral_clip_every=50000, spectrum_mode='fixed',
                         sigma_min=0.0, sigma_max=1.0):
    """Map square hidden weights to Pion and all remaining parameters to Adam.

    Non-square Linear weights (the input heads, input_dim != hidden_dim) are
    moved to the Adam group so that only the square hidden-layer weights are
    rotated by Pion. ``head_lr`` overrides the Adam-group learning rate and
    ``spectral_clip_lr`` overrides the gradient-descent step inside spectral
    clipping; both default to ``lr`` (backward compatible).
    """
    hidden = pion_named_weights(network)
    if not hidden:
        raise ValueError('No hidden Linear/Conv2d weights were found for Pion')
    pion_params, head_params = [], []
    for name, parameter in hidden:
        if parameter.ndim == 2 and parameter.shape[0] != parameter.shape[1]:
            head_params.append((name, parameter))  # input head: rectangular
        else:
            pion_params.append((name, parameter))  # hidden layer: square
    if not pion_params:
        raise ValueError('No square hidden Linear weights were found for Pion rotation')
    hidden_ids = {id(parameter) for _, parameter in hidden}
    other = [(name, parameter) for name, parameter in network.named_parameters()
             if parameter.requires_grad and id(parameter) not in hidden_ids]
    groups = [dict(params=[p for _, p in pion_params],
                   param_names=[n for n, _ in pion_params],
                   update='pion', lr=lr)]
    adam_params = head_params + other
    if adam_params:
        groups.append(dict(params=[p for _, p in adam_params],
                           param_names=[n for n, _ in adam_params],
                           update='adam',
                           lr=(head_lr if head_lr is not None else lr)))
    return Pion(groups, lr=lr, rms_constant=rms_constant, exponential=exponential,
                eps=eps, adam_eps=adam_eps, betas=betas, mode=mode,
                grad_preprocess=grad_preprocess, weight_decay=weight_decay,
                shampoo_update_freq=shampoo_update_freq, norm_mode=norm_mode, rho=rho,
                spectral_clip_alpha=spectral_clip_alpha,
                spectral_clip_every=spectral_clip_every,
                spectral_clip_lr=spectral_clip_lr,
                spectrum_mode=spectrum_mode,
                sigma_min=sigma_min, sigma_max=sigma_max)
