"""Optional initial spectra for Pion's selected hidden weights.

Normalized directions use one flattened input row per output neuron/filter.
An explicit gain sets row norms or the orthogonal thin spectrum; distribution
initializers retain their stated fan conventions. Identity sets the rectangular
diagonal to the gain. Output heads are untouched.
"""

import math

import torch
from torch import nn

from pion_init_options import (
    PION_INITIALIZATIONS,
    PION_INITIALIZATION_ALIASES,
    canonicalize_pion_initialization,
)


def validate_pion_initialization(mode, *, gain=None, std=0.02, init_gain=None):
    """Validate active Pion settings without consuming random numbers."""
    mode = canonicalize_pion_initialization(mode)
    if mode == 'benchmark':
        if gain is not None:
            raise ValueError('pion_init_gain requires a non-benchmark pion_init')
        return
    resolved_gain = gain if gain is not None else (init_gain if init_gain is not None else 1.0)
    if not math.isfinite(float(resolved_gain)) or float(resolved_gain) <= 0:
        raise ValueError('Pion initialization gain must be finite and positive')
    if mode == 'gaussian':
        if not math.isfinite(float(std)) or float(std) <= 0:
            raise ValueError('pion_init_std must be finite and positive')
        if not 0 < float(std) * float(resolved_gain) < float('inf'):
            raise ValueError('Pion effective Gaussian standard deviation must be finite and positive')


def _normalize_output_neurons(parameter, gain, distribution_name):
    """Share the original Gaussian row-normalization operation sequence."""
    flat = parameter.reshape(parameter.shape[0], -1)
    norms = torch.linalg.vector_norm(flat, dim=1, keepdim=True)
    if bool(torch.any(norms == 0)):
        raise RuntimeError(f'Cannot normalize a zero {distribution_name} neuron')
    flat.div_(norms).mul_(gain)
    # reshape may copy non-contiguous convolution weights; write back explicitly.
    parameter.copy_(flat.reshape_as(parameter))


@torch.no_grad()
def initialize_pion_weights(named_weights, *, mode='benchmark', gain=None,
                            std=0.02, init_gain=None, weight_init='orthogonal',
                            image_network=False):
    """Initialize only selected hidden weights and return serializable provenance.

    Benchmark is a true no-op, including RNG state. Effective gain uses
    explicit gain, then init_gain, then one. Convolutions retain PyTorch's fan
    convention; neuron norms and spectra use the flattened [out_channels,
    input_channels * kernel_height * kernel_width] matrix.
    """
    requested_mode = mode
    mode = canonicalize_pion_initialization(mode)
    validate_pion_initialization(mode, gain=gain, std=std, init_gain=init_gain)
    named_weights = list(named_weights)
    if mode == 'benchmark':
        distribution = ('orthogonal' if weight_init == 'orthogonal' else
                        ('xavier_uniform' if image_network else 'xavier_normal'))
        default_gain = math.sqrt(2) if weight_init == 'orthogonal' else 1.0
        effective_gain = (default_gain if image_network or init_gain is None
                          else float(init_gain))
        gain_source = 'benchmark_network_initialization'
    else:
        distribution = mode
        effective_gain = float(gain if gain is not None else
                               (init_gain if init_gain is not None else 1.0))
        gain_source = ('pion_init_gain' if gain is not None else
                       ('init_gain' if init_gain is not None else 'unit_default'))

    normalized = mode in ('normalized_gaussian', 'normalized_uniform')
    kaiming = mode in ('kaiming_normal', 'kaiming_uniform')
    layers = []
    for name, parameter in named_weights:
        if parameter.ndim < 2:
            raise ValueError('Pion initialization expects hidden matrix or convolution weights')
        fan_in, fan_out = nn.init._calculate_fan_in_and_fan_out(parameter)
        if mode == 'xavier_normal':
            nn.init.xavier_normal_(parameter, gain=effective_gain)
        elif mode == 'xavier_uniform':
            nn.init.xavier_uniform_(parameter, gain=effective_gain)
        elif mode == 'kaiming_normal':
            nn.init.kaiming_normal_(parameter, a=0, mode='fan_in', nonlinearity='relu')
            parameter.mul_(effective_gain)
        elif mode == 'kaiming_uniform':
            nn.init.kaiming_uniform_(parameter, a=0, mode='fan_in', nonlinearity='relu')
            parameter.mul_(effective_gain)
        elif mode == 'gaussian':
            nn.init.normal_(parameter, mean=0.0, std=float(std) * effective_gain)
        elif mode == 'normalized_gaussian':
            # Preserve the original Gaussian draw and div/mul sequence.
            nn.init.normal_(parameter, mean=0.0, std=1.0)
            _normalize_output_neurons(parameter, effective_gain, 'Gaussian')
        elif mode == 'uniform':
            bound = effective_gain / math.sqrt(fan_in)
            nn.init.uniform_(parameter, a=-bound, b=bound)
        elif mode == 'normalized_uniform':
            nn.init.uniform_(parameter, a=-1.0, b=1.0)
            _normalize_output_neurons(parameter, effective_gain, 'Uniform')
        elif mode == 'orthogonal':
            # Legacy uniform_spectrum used this exact QR-based implementation.
            nn.init.orthogonal_(parameter, gain=effective_gain)
        elif mode == 'identity':
            # Identity in Pion's flattened kernel coordinates, not a Dirac convolution.
            flat = parameter.reshape(parameter.shape[0], -1)
            nn.init.eye_(flat).mul_(effective_gain)
            parameter.copy_(flat.reshape_as(parameter))

        layer = {
            'name': name,
            'shape': list(parameter.shape),
            'matrix_shape': [parameter.shape[0], parameter.numel() // parameter.shape[0]],
            'fan_in': fan_in, 'fan_out': fan_out,
            'distribution': distribution, 'gain': effective_gain,
        }
        if mode == 'gaussian':
            layer['gaussian_std'] = float(std) * effective_gain
        elif normalized:
            layer['initial_neuron_l2_norm'] = effective_gain
            layer['normalization_axis'] = 'flattened_input_per_output_neuron'
            layer['normalization_norm'] = 'l2'
            if mode == 'normalized_gaussian':
                layer['direction_gaussian_std'] = 1.0
            else:
                layer['direction_uniform_bounds'] = [-1.0, 1.0]
        elif mode in ('orthogonal', 'identity'):
            layer['initial_thin_singular_value'] = effective_gain
            if mode == 'identity':
                layer['identity_implementation'] = 'torch_nn_init_eye_flattened'
        elif mode == 'uniform':
            layer['uniform_bounds'] = [-bound, bound]
            layer['entry_variance'] = effective_gain ** 2 / (3.0 * fan_in)
        elif mode in ('xavier_normal', 'xavier_uniform'):
            layer['entry_variance'] = 2.0 * effective_gain ** 2 / (fan_in + fan_out)
            if mode == 'xavier_uniform':
                bound = effective_gain * math.sqrt(6.0 / (fan_in + fan_out))
                layer['uniform_bounds'] = [-bound, bound]
        elif kaiming:
            layer.update({
                'kaiming_mode': 'fan_in', 'kaiming_nonlinearity': 'relu',
                'kaiming_a': 0.0, 'post_initialization_gain': effective_gain,
                'entry_variance': 2.0 * effective_gain ** 2 / fan_in,
            })
            if mode == 'kaiming_uniform':
                bound = effective_gain * math.sqrt(6.0 / fan_in)
                layer['uniform_bounds'] = [-bound, bound]
        layers.append(layer)

    return {
        'hidden_distribution': distribution,
        'hidden_gain': effective_gain,
        'head_initialization': 'unchanged_benchmark_setting',
        'weight_init_field': 'benchmark_network_initialization_before_pion_override',
        'hidden_weights': [name for name, _ in named_weights],
        'convolution_fan_convention': 'torch_nn_init_tensor_shape',
        'protocol': 'pion_hidden_initialization_v3',
        'requested_mode': requested_mode,
        'canonical_mode': mode,
        'gain_source': gain_source,
        'normalization_axis': ('flattened_input_per_output_neuron' if normalized else None),
        'normalization_norm': ('l2' if normalized else None),
        'gaussian_base_std': float(std) if mode == 'gaussian' else None,
        'gaussian_effective_std': float(std) * effective_gain if mode == 'gaussian' else None,
        # Preserve the old provenance key for readers of uniform_spectrum runs.
        'uniform_spectrum_implementation': 'torch_nn_init_orthogonal_qr' if mode == 'orthogonal' else None,
        'orthogonal_implementation': 'torch_nn_init_orthogonal_qr' if mode == 'orthogonal' else None,
        'kaiming_mode': 'fan_in' if kaiming else None,
        'kaiming_nonlinearity': 'relu' if kaiming else None,
        'kaiming_a': 0.0 if kaiming else None,
        'layers': layers,
    }
