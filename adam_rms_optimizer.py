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




def _normalized_direction(direction, rms_constant, rms_eps):
    """Adam direction divided by its RMS, with the defined epsilon floor."""
    rms = direction.square().mean().sqrt()
    return direction * (rms_constant / rms.clamp_min(rms_eps))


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
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for parameter in group['params']:
                gradient = parameter.grad
                if gradient is None:
                    continue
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
                step = state['step'].item()
                correction1 = 1 - beta1 ** step
                denominator = (second.sqrt() / math.sqrt(1 - beta2 ** step)).add_(group['adam_eps'])
                direction = first / denominator / correction1
                if group['lr'] == 0:
                    continue
                if group['update'] == 'adam_update_rms':
                    direction = _normalized_direction(
                        direction, group['rms_constant'], group['rms_eps'])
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
