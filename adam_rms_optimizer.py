"""Adam with optional per-hidden-weight update RMS normalization.

For an Adam direction D = m_hat / (sqrt(v_hat) + adam_eps), the hidden
parameter update is -lr * c * D / max(RMS(D), rms_eps). This is an additive
update, so its RMS is lr * c whenever RMS(D) >= rms_eps (up to floating-point
roundoff). It does not normalize weights, project a tangent, or constrain a
spectrum. Output heads, biases and other non-hidden parameters use ordinary
Adam. The gradient supplied here already contains the training loss penalties
and any global gradient clipping performed by the agent.
"""

import math

import torch
from torch.optim import Optimizer

from pion_optimizer import pion_named_weights


def _validate_group(group):
    if not math.isfinite(group['lr']) or group['lr'] < 0:
        raise ValueError('Adam update RMS learning rate must be finite and non-negative')
    for name in ('rms_constant', 'rms_eps', 'adam_eps'):
        if not math.isfinite(group[name]) or group[name] <= 0:
            raise ValueError(f'Adam update RMS {name} must be finite and positive')
    if len(group['betas']) != 2 or any(not 0 <= b < 1 for b in group['betas']):
        raise ValueError('Adam betas must be in [0, 1)')
    if group['update'] not in ('adam_update_rms', 'adam'):
        raise ValueError('Parameter group update must be adam_update_rms or adam')
    if group.get('weight_decay', 0) != 0:
        raise ValueError('Adam update RMS does not support weight decay')


def _normalized_direction(direction, rms_constant, rms_eps):
    """Normalize without squaring the unscaled values or overflowing alpha.

    The max-absolute-value reduction makes the squared terms bounded by one.
    The epsilon floor affects only vanishing updates; a zero direction stays
    exactly zero. All reductions stay on the parameter's device.
    """
    largest = direction.abs().amax()
    # Use a unit denominator only for zero, preserving subnormal values.
    safe_largest = torch.where(largest == 0, torch.ones_like(largest), largest)
    scaled = direction / safe_largest
    rms = largest * scaled.square().mean().sqrt()
    return scaled * (largest / rms.clamp_min(rms_eps)) * rms_constant


class AdamUpdateRMS(Optimizer):
    """Explicit ``adam_update_rms`` hidden groups and ordinary ``adam`` groups.

    Both groups retain Adam's first and second moments and bias correction.
    Standard parameter groups, closures, schedulers and optimizer checkpoints
    are supported. This implementation is for real dense floating-point
    parameters; fused, capturable and differentiable optimizer modes are not
    implemented.
    """

    def __init__(self, params, lr=3e-4, rms_constant=0.2,
                 betas=(0.9, 0.999), adam_eps=1e-5, rms_eps=1e-12):
        defaults = dict(lr=lr, rms_constant=rms_constant, betas=betas,
                        adam_eps=adam_eps, rms_eps=rms_eps,
                        update='adam_update_rms')
        _validate_group(defaults)
        super().__init__(params, defaults)
        for group in self.param_groups:
            _validate_group(group)
            for parameter in group['params']:
                if not parameter.is_floating_point():
                    raise ValueError('Adam update RMS requires real floating-point parameters')
                if not parameter.numel():
                    raise ValueError('Adam update RMS requires nonempty parameters')
                if group['update'] == 'adam_update_rms' and parameter.ndim < 2:
                    raise ValueError('Adam update RMS groups require matrix or convolution weights')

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
                    raise RuntimeError('Adam update RMS does not support sparse gradients')
                if not torch.isfinite(gradient).all():
                    raise FloatingPointError('Adam update RMS received a non-finite gradient')
                state = self.state[parameter]
                if not state:
                    state['step'] = torch.zeros((), dtype=torch.float32)
                    state['exp_avg'] = torch.zeros_like(parameter)
                    state['exp_avg_sq'] = torch.zeros_like(parameter)
                state['step'].add_(1)
                beta1, beta2 = group['betas']
                first, second = state['exp_avg'], state['exp_avg_sq']
                first.lerp_(gradient, 1 - beta1)
                second.mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
                if not torch.isfinite(first).all() or not torch.isfinite(second).all():
                    raise FloatingPointError('Adam update RMS moment buffers became non-finite')
                step = state['step'].item()
                correction1 = 1 - beta1 ** step
                denominator = (second.sqrt() / math.sqrt(1 - beta2 ** step)).add_(group['adam_eps'])
                direction = first / denominator / correction1
                if not torch.isfinite(direction).all():
                    raise FloatingPointError('Adam update RMS direction became non-finite')
                if group['lr'] == 0:
                    continue
                if group['update'] == 'adam_update_rms':
                    direction = _normalized_direction(
                        direction, group['rms_constant'], group['rms_eps'])
                    if not torch.isfinite(direction).all():
                        raise FloatingPointError('Adam update RMS normalized direction became non-finite')
                    parameter.add_(direction, alpha=-group['lr'])
                else:
                    # Keep the same operation order as PPO's original Adam.
                    parameter.addcdiv_(first, denominator, value=-group['lr'] / correction1)
        return loss


def build_adam_rms_optimizer(network, lr, rms_constant=0.2,
                             betas=(0.9, 0.999), adam_eps=1e-5):
    """Apply update RMS only to the same structural hidden weights as Pion.

    A convolution is normalized as one flattened weight matrix. Its output
    channels are not normalized independently. Explicit policy/value output
    heads are excluded regardless of their dimensions.
    """
    hidden = pion_named_weights(network)
    if not hidden:
        raise ValueError('No hidden Linear/Conv2d weights were found for Adam update RMS')
    hidden_ids = {id(parameter) for _, parameter in hidden}
    other = [(name, parameter) for name, parameter in network.named_parameters()
             if parameter.requires_grad and id(parameter) not in hidden_ids]
    groups = [dict(params=[p for _, p in hidden], param_names=[n for n, _ in hidden],
                   update='adam_update_rms')]
    if other:
        groups.append(dict(params=[p for _, p in other], param_names=[n for n, _ in other],
                           update='adam'))
    return AdamUpdateRMS(groups, lr=lr, rms_constant=rms_constant,
                         betas=betas, adam_eps=adam_eps)
