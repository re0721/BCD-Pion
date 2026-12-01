"""Hyperball optimizer: fix weight Frobenius norm, update directions only.

Implements the Hyperball wrapper (Wen et al., 2026, "Hyperball Optimization")
on top of an Adam base direction. For each hidden Linear/Conv weight the update
is

    u       = m_hat / (sqrt(v_hat) + adam_eps)      # Adam direction
    u_hat   = u / ||u||_F                            # unit Frobenius
    W_tilde = W - lr * R * u_hat                     # step of length lr * R
    W_next  = R * W_tilde / ||W_tilde||_F            # project back to radius R

where R = ||W_0||_F is fixed at initialization. This keeps the weight norm and
the update norm constant, so the optimizer navigates primarily through weight
directions (the radial degree of freedom is removed). Output heads, biases and
other non-hidden parameters use ordinary Adam. The gradient supplied here
already contains the training loss penalties and any global gradient clipping
performed by the agent.
"""

import math

import torch
from torch.optim import Optimizer

from pion_optimizer import pion_named_weights


def _validate_group(group):
    if not math.isfinite(group['lr']) or group['lr'] < 0:
        raise ValueError('Hyperball learning rate must be finite and non-negative')
    for name in ('eps', 'adam_eps'):
        if not math.isfinite(group[name]) or group[name] <= 0:
            raise ValueError(f'Hyperball {name} must be finite and positive')
    if len(group['betas']) != 2 or any(not 0 <= b < 1 for b in group['betas']):
        raise ValueError('Hyperball betas must be in [0, 1)')
    if group['update'] not in ('hyperball', 'adam'):
        raise ValueError('Parameter group update must be hyperball or adam')
    if group.get('weight_decay', 0) != 0:
        raise ValueError('Hyperball does not support weight decay')


def _frobenius_norm(x):
    return x.square().sum().sqrt()


def _unit_frobenius(direction, eps):
    """Return ``direction / ||direction||_F`` without overflowing.

    The max-absolute-value reduction keeps the squared terms bounded by one.
    A zero direction stays exactly zero. All reductions stay on the parameter's
    device.
    """
    largest = direction.abs().amax()
    # Use a unit denominator only for zero, preserving subnormal values.
    safe_largest = torch.where(largest == 0, torch.ones_like(largest), largest)
    scaled = direction / safe_largest
    norm = scaled.square().sum().sqrt()
    return scaled / norm.clamp_min(eps)


class Hyperball(Optimizer):
    """Explicit ``hyperball`` hidden groups and ordinary ``adam`` groups.

    Both groups retain Adam's first and second moments and bias correction.
    Standard parameter groups, closures, schedulers and optimizer checkpoints
    are supported. This implementation is for real dense floating-point
    parameters; fused, capturable and differentiable optimizer modes are not
    implemented.
    """

    def __init__(self, params, lr=3e-4, betas=(0.9, 0.999), adam_eps=1e-5,
                 eps=1e-12):
        defaults = dict(lr=lr, betas=betas, adam_eps=adam_eps, eps=eps,
                        update='hyperball')
        _validate_group(defaults)
        super().__init__(params, defaults)
        for group in self.param_groups:
            _validate_group(group)
            for parameter in group['params']:
                if not parameter.is_floating_point():
                    raise ValueError('Hyperball requires real floating-point parameters')
                if not parameter.numel():
                    raise ValueError('Hyperball requires nonempty parameters')
                if group['update'] == 'hyperball' and parameter.ndim < 2:
                    raise ValueError('Hyperball groups require matrix or convolution weights')

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            _validate_group(group)
            for parameter in group['params']:
                gradient = parameter.grad
                if gradient is None:
                    continue
                if gradient.is_sparse:
                    raise RuntimeError('Hyperball does not support sparse gradients')
                if not torch.isfinite(gradient).all():
                    raise FloatingPointError('Hyperball received a non-finite gradient')
                state = self.state[parameter]
                if not state:
                    state['step'] = torch.zeros((), dtype=torch.float32)
                    state['exp_avg'] = torch.zeros_like(parameter)
                    state['exp_avg_sq'] = torch.zeros_like(parameter)
                    if group['update'] == 'hyperball':
                        # Fix the radius to the initial Frobenius norm.
                        state['radius'] = _frobenius_norm(parameter.detach())
                state['step'].add_(1)
                beta1, beta2 = group['betas']
                first, second = state['exp_avg'], state['exp_avg_sq']
                first.lerp_(gradient, 1 - beta1)
                second.mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
                if not torch.isfinite(first).all() or not torch.isfinite(second).all():
                    raise FloatingPointError('Hyperball moment buffers became non-finite')
                step = state['step'].item()
                correction1 = 1 - beta1 ** step
                denominator = (second.sqrt() / math.sqrt(1 - beta2 ** step)).add_(group['adam_eps'])
                direction = first / denominator / correction1
                if not torch.isfinite(direction).all():
                    raise FloatingPointError('Hyperball direction became non-finite')
                if group['lr'] == 0:
                    continue
                if group['update'] == 'hyperball':
                    radius = state['radius']
                    u_hat = _unit_frobenius(direction, group['eps'])
                    if not torch.isfinite(u_hat).all():
                        raise FloatingPointError('Hyperball normalized direction became non-finite')
                    unprojected = parameter - group['lr'] * radius * u_hat
                    projected = radius * unprojected / _frobenius_norm(unprojected).clamp_min(group['eps'])
                    if not torch.isfinite(projected).all():
                        raise FloatingPointError('Hyperball projected parameter became non-finite')
                    parameter.copy_(projected)
                else:
                    # Keep the same operation order as PPO's original Adam.
                    parameter.addcdiv_(first, denominator, value=-group['lr'] / correction1)
        return loss


def build_hyperball_optimizer(network, lr, betas=(0.9, 0.999), adam_eps=1e-5):
    """Apply Hyperball only to the same structural hidden weights as Pion.

    A convolution is normalized as one flattened weight matrix. Its output
    channels are not normalized independently. Explicit policy/value output
    heads are excluded regardless of their dimensions.
    """
    hidden = pion_named_weights(network)
    if not hidden:
        raise ValueError('No hidden Linear/Conv2d weights were found for Hyperball')
    hidden_ids = {id(parameter) for _, parameter in hidden}
    other = [(name, parameter) for name, parameter in network.named_parameters()
             if parameter.requires_grad and id(parameter) not in hidden_ids]
    groups = [dict(params=[p for _, p in hidden], param_names=[n for n, _ in hidden],
                   update='hyperball')]
    if other:
        groups.append(dict(params=[p for _, p in other], param_names=[n for n, _ in other],
                           update='adam'))
    return Hyperball(groups, lr=lr, betas=betas, adam_eps=adam_eps)
