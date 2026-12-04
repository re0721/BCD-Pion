"""Scheduled direction, amplitude and coupling updates: W=U C(R) diag(s) V.T.

U/V start as orthonormal bases. Taylor2 rotations preserve them approximately;
s is the true singular spectrum only for orthonormal U/V and R=0.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import Optimizer

from pion_initialization import initialize_pion_weights


class _SymmetricSqrt(torch.autograd.Function):
    @staticmethod
    def forward(ctx, matrix):
        eigenvalues, vectors = torch.linalg.eigh(matrix)
        roots = eigenvalues.sqrt()
        ctx.save_for_backward(roots, vectors)
        return (vectors * roots) @ vectors.T

    @staticmethod
    def backward(ctx, gradient):
        # Solve S X + X S = sym(gradient). Eigenvalue SUMS make this
        # derivative well-defined for repeated positive eigenvalues at R=0.
        roots, vectors = ctx.saved_tensors
        symmetric = 0.5 * (gradient + gradient.T)
        local = vectors.T @ symmetric @ vectors
        solution = local / (roots[:, None] + roots[None, :])
        return vectors @ solution @ vectors.T


def _sqrtm_psd(matrix):
    """Principal SPD square root with its Sylvester-equation derivative."""
    return _SymmetricSqrt.apply(matrix)


def _clip_spectral_norm(matrix, rho_max):
    norm = torch.linalg.svdvals(matrix).max()
    if norm > rho_max:
        matrix = matrix * (rho_max / norm)
    return matrix


def _rotate(basis, gradient, h):
    """Apply (I + h*A + h**2*A**2/2), where h=learning_rate*alpha.

    A = basis @ gradient.T - gradient @ basis.T. Multiplying by A in
    factored form gives the same Taylor2 polynomial for rectangular bases,
    without forming an ambient square matrix or changing the update map.
    """
    def action(value):
        return basis @ (gradient.T @ value) - gradient @ (basis.T @ value)

    first = action(basis)
    return basis + h * first + 0.5 * h**2 * action(first)


class BCDLinear(nn.Module):
    """Linear layer with Taylor2-rotated bases, learnable amplitudes and coupling."""
    def __init__(self, in_features, out_features, bias=True, couple=False,
                 device=None, dtype=None):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        rank = min(in_features, out_features)
        self.couple = bool(couple) and rank > 1
        factory = dict(device=device, dtype=dtype)
        self.u = nn.Parameter(torch.empty(out_features, rank, **factory))
        self.v = nn.Parameter(torch.empty(in_features, rank, **factory))
        nn.init.orthogonal_(self.u)
        nn.init.orthogonal_(self.v)
        self.s = nn.Parameter(torch.ones(rank, **factory))
        first = (rank + 1) // 2
        self.R = (nn.Parameter(torch.zeros(first, rank-first, **factory))
                  if self.couple else None)
        self.bias = nn.Parameter(torch.zeros(out_features, **factory)) if bias else None

    def _effective_u(self):
        if not self.couple:
            return self.u
        first = self.R.shape[0]
        e1, e2 = self.u[:, :first], self.u[:, first:]
        eye = torch.eye(self.R.shape[1], device=self.R.device, dtype=self.R.dtype)
        s = _sqrtm_psd(eye - self.R.T @ self.R)
        return torch.cat((e1, e1 @ self.R + e2 @ s), dim=1)

    def effective_weight(self):
        return (self._effective_u() * self.s) @ self.v.T

    @property
    def weight(self):
        return self.effective_weight()

    def forward(self, inputs):
        return F.linear(inputs, self.weight, self.bias)


class BCDPion(Optimizer):
    """Direction, coupling and amplitude coordinate updates.

    For L(W), U grad_U.T-grad_U U.T = W grad_W.T-grad_W W.T,
    including nonzero R. V's generator has the transpose sign required
    by W's right rotation. Factor gradients respect accumulation and PPO
    gradient clipping, without persistent forward hooks. A refresh callback
    recomputes the minibatch gradient between coordinate updates, as used by
    PPO. Without refresh, step uses the supplied gradient snapshot throughout.
    """
    def __init__(self, bcd_modules, other_params, lr=1e-4, rms_constant=0.2, eps=1e-12,
                 mode='alternate', sigma_min=0.1, sigma_max=4.0,
                 spectrum_lr=None, spectrum_every=5,
                 rho_max=0.7, couple_lr=None, couple_every=5,
                 betas=(0.9, 0.999), adam_eps=1e-5):
        self.bcd_modules = list(bcd_modules)
        params = [p for m in self.bcd_modules
                  for p in (m.u, m.v, m.s, m.R) if p is not None]
        ids = {id(p) for p in params}
        groups = [dict(params=params, update='bcd', lr=lr,
                       rms_constant=rms_constant, eps=eps, mode=mode, step=0,
                       sigma_min=sigma_min, sigma_max=sigma_max,
                       spectrum_lr=lr if spectrum_lr is None else spectrum_lr,
                       spectrum_every=spectrum_every, rho_max=rho_max,
                       couple_lr=lr if couple_lr is None else couple_lr,
                       couple_every=couple_every)]
        adam_params = [p for p in other_params if id(p) not in ids and p.requires_grad]
        if adam_params:
            groups.append(dict(params=adam_params, update='adam', lr=lr,
                               betas=betas, eps=adam_eps))
        super().__init__(groups, dict(lr=lr, betas=betas, eps=adam_eps))

    @staticmethod
    def _active_sides(mode, step):
        if mode == 'left_only':
            return True, False
        if mode == 'right_only':
            return False, True
        if mode == 'alternate':
            return step % 2 == 0, step % 2 != 0
        return True, True

    @torch.no_grad()
    def _update_directions(self, module):
        group = self.param_groups[0]
        do_u, do_v = self._active_sides(group['mode'], group['step'])
        u, v = module.u, module.v
        gu, gv = u.grad if do_u else None, v.grad if do_v else None
        if gu is not None or gv is not None:
            w = module.weight
            tangent = torch.zeros_like(w)
            if gu is not None:
                tangent += u @ (gu.T @ w) - gu @ (u.T @ w)
            if gv is not None:
                tangent += (w @ gv) @ v.T - (w @ v) @ gv.T
            alpha = (group['rms_constant'] * math.sqrt(w.numel())
                     / (tangent.norm() + group['eps']))
            h = group['lr'] * alpha
            if gu is not None:
                u.copy_(_rotate(u, gu, h))
            if gv is not None:
                v.copy_(_rotate(v, gv, h))

    @torch.no_grad()
    def _update_coupling(self, module):
        group = self.param_groups[0]
        if module.couple and module.R.grad is not None:
            proposal = module.R - group['couple_lr'] * module.R.grad
            module.R.copy_(_clip_spectral_norm(proposal, group['rho_max']))

    @torch.no_grad()
    def _update_spectrum(self, module):
        group = self.param_groups[0]
        if module.s.grad is not None:
            module.s.add_(module.s.grad, alpha=-group['spectrum_lr'])
            module.s.clamp_(group['sigma_min'], group['sigma_max'])

    @torch.no_grad()
    def step(self, closure=None, *, refresh=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self.param_groups[0]['step'] += 1
        for module in self.bcd_modules:
            self._update_directions(module)
        group = self.param_groups[0]
        if (group['step'] % group['couple_every'] == 0
                and any(m.couple for m in self.bcd_modules)):
            if refresh is not None:
                with torch.enable_grad():
                    refresh()
            for module in self.bcd_modules:
                self._update_coupling(module)
        if group['step'] % group['spectrum_every'] == 0:
            if refresh is not None:
                with torch.enable_grad():
                    refresh()
            for module in self.bcd_modules:
                self._update_spectrum(module)
        for group in self.param_groups[1:]:
            for p in group['params']:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state.update(step=0, exp_avg=torch.zeros_like(p),
                                 exp_avg_sq=torch.zeros_like(p))
                state['step'] += 1
                b1, b2 = group['betas']
                state['exp_avg'].lerp_(p.grad, 1-b1)
                state['exp_avg_sq'].mul_(b2).addcmul_(p.grad, p.grad, value=1-b2)
                denom = state['exp_avg_sq'].sqrt() / math.sqrt(1-b2**state['step'])
                denom.add_(group['eps'])
                p.addcdiv_(state['exp_avg'], denom,
                           value=-group['lr']/(1-b1**state['step']))
        return loss


def _svd_initialize_bcd(module, mode, gain):
    """Initialize a BCDLinear from the SVD of a weight drawn by a Pion init scheme.

    U/V stay orthonormal (SVD factors); only the initial spectrum s changes.
    R stays zero. 'orthogonal'/'benchmark' keep the default unit-spectrum init.
    """
    if mode in ('orthogonal', 'benchmark'):
        return
    w0 = torch.empty(module.out_features, module.in_features,
                     device=module.u.device, dtype=module.u.dtype)
    initialize_pion_weights([('_bcd_init', w0)], mode=mode, gain=gain)
    u, s, vh = torch.linalg.svd(w0, full_matrices=False)
    module.u.copy_(u)
    module.s.copy_(s)
    module.v.copy_(vh.T)


def convert_hidden_to_bcd(network, couple=True, init_mode='orthogonal', init_gain=None):
    """Convert square Linear weights into BCDLinear factors.

    Default init is the original BCD unit spectrum: U/V orthonormal, s=1, R=0.
    Any other init_mode draws a full weight with a Pion scheme and stores its
    SVD factors (U/V orthonormal, s = singular values). Bias, device, dtype,
    training mode and requires_grad flags are retained. Selection depends only
    on weight shape, including square inputs or heads.
    """
    swapped = []
    for parent in tuple(network.modules()):
        for name, child in tuple(parent.named_children()):
            if isinstance(child, nn.Linear) and child.in_features == child.out_features:
                bcd = BCDLinear(child.in_features, child.out_features,
                                bias=child.bias is not None, couple=couple,
                                device=child.weight.device, dtype=child.weight.dtype)
                with torch.no_grad():
                    if child.bias is not None:
                        bcd.bias.copy_(child.bias)
                    _svd_initialize_bcd(bcd, init_mode, init_gain)
                for p in (bcd.u, bcd.v, bcd.s, bcd.R):
                    if p is not None:
                        p.requires_grad_(child.weight.requires_grad)
                if child.bias is not None:
                    bcd.bias.requires_grad_(child.bias.requires_grad)
                bcd.train(child.training)
                setattr(parent, name, bcd)
                swapped.append(name)
    return swapped


def build_bcd_pion_optimizer(network, lr, rms_constant=0.2, eps=1e-12, mode='alternate',
                             sigma_min=0.1, sigma_max=4.0, spectrum_lr=None, spectrum_every=5,
                             rho_max=0.7, couple_lr=None, couple_every=5,
                             betas=(0.9, 0.999), adam_eps=1e-5):
    modules = [m for m in network.modules() if isinstance(m, BCDLinear)]
    return BCDPion(modules, network.parameters(), lr=lr, rms_constant=rms_constant,
                   eps=eps, mode=mode, sigma_min=sigma_min, sigma_max=sigma_max,
                   spectrum_lr=spectrum_lr, spectrum_every=spectrum_every,
                   rho_max=rho_max, couple_lr=couple_lr, couple_every=couple_every,
                   betas=betas, adam_eps=adam_eps)
