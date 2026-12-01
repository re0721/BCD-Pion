"""Full bilateral Cayley reparameterization with persistent learned coordinates.

Each selected hidden weight is W = C(A) W0 C(B), where W0 is frozen,
A and B are dense skew-symmetric matrices, and
C(A) = solve(I - A / 2, I + A / 2). Only strict-upper coordinates are
trainable. There is no block restriction, sampling, polynomial approximation,
projection/reset, or optimizer-specific update in this module.

A convolution preserves the singular values of its flattened kernel matrix,
not those of the full spatial convolution operator. Ordinary PPO optimizers
learn the coordinates and the remaining parameters through autograd.
"""

import math

import torch
from torch import nn
from torch.nn.utils import parametrize

from pion_optimizer import pion_named_weights


def skew_from_coordinates(coordinates, size, indices=None):
    """Construct a real skew matrix from its independent upper entries."""
    if size < 1 or coordinates.ndim != 1 or coordinates.numel() != size * (size - 1) // 2:
        raise ValueError('Cayley coordinates must contain the strict upper triangle')
    if indices is None:
        indices = torch.triu_indices(size, size, offset=1, device=coordinates.device)
    upper = coordinates.new_zeros((size, size))
    upper[indices[0], indices[1]] = coordinates
    return upper - upper.T


def cayley_map(skew):
    """Exact dense half-step Cayley map; callers supply a skew matrix."""
    if skew.ndim != 2 or skew.shape[0] != skew.shape[1]:
        raise ValueError('Cayley requires a square skew-symmetric matrix')
    identity = torch.eye(skew.shape[0], dtype=skew.dtype, device=skew.device)
    return torch.linalg.solve(identity - 0.5 * skew, identity + 0.5 * skew)


def bilateral_cayley(weight, left_coordinates, right_coordinates,
                     left_indices=None, right_indices=None):
    """Apply full Cayley factors to a weight, solving directly against W.

    Solving against W avoids storing two explicit orthogonal factors. The
    systems still have full row/column dimensions, so this is algebraically
    identical to C(A) @ W @ C(B), with no low-rank approximation.
    """
    if weight.ndim < 2 or not weight.numel() or not weight.is_floating_point():
        raise ValueError('Cayley requires a nonempty real matrix or convolution weight')
    rows, columns = weight.shape[0], weight.numel() // weight.shape[0]
    # LAPACK/CUDA solve does not support half/bfloat16. Float64 references
    # remain float64, and the effective weight retains its original dtype.
    dtype = torch.float64 if weight.dtype == torch.float64 else torch.float32
    with torch.autocast(device_type=weight.device.type, enabled=False):
        w = weight.reshape(rows, columns).to(dtype=dtype)
        a = skew_from_coordinates(left_coordinates.to(dtype=dtype), rows, left_indices)
        b = skew_from_coordinates(right_coordinates.to(dtype=dtype), columns, right_indices)
        left_identity = torch.eye(rows, dtype=dtype, device=w.device)
        right_identity = torch.eye(columns, dtype=dtype, device=w.device)
        left = torch.linalg.solve(left_identity - 0.5 * a, w + 0.5 * (a @ w))
        # (I+B/2) and (I-B/2)^-1 commute, permitting a right-side solve.
        result = torch.linalg.solve((right_identity - 0.5 * b).T,
                                    (left + 0.5 * (left @ b)).T).T
        return result.reshape_as(weight).to(dtype=weight.dtype)


class CayleyWeight(nn.Module):
    """Parametrization of one initialized weight by two full Cayley factors."""

    def __init__(self, weight):
        super().__init__()
        if weight.ndim < 2 or not weight.numel() or not weight.is_floating_point():
            raise ValueError('Cayley requires a nonempty real matrix or convolution weight')
        rows, columns = weight.shape[0], weight.numel() // weight.shape[0]
        self.left_coordinates = nn.Parameter(weight.new_zeros(rows * (rows - 1) // 2))
        self.right_coordinates = nn.Parameter(weight.new_zeros(columns * (columns - 1) // 2))
        self.register_buffer('left_indices', torch.triu_indices(rows, rows, 1, device=weight.device),
                             persistent=False)
        self.register_buffer('right_indices', torch.triu_indices(columns, columns, 1, device=weight.device),
                             persistent=False)
        self._cached_weight = None
        self._cached_key = None
        self._effective_gradient = None

    def clear_cache(self):
        self._cached_weight = None
        self._cached_key = None

    def clear_gradient(self):
        self._effective_gradient = None

    def _apply(self, fn, recurse=True):
        self.clear_cache()
        self.clear_gradient()
        return super()._apply(fn, recurse=recurse)

    def _load_from_state_dict(self, *args, **kwargs):
        self.clear_cache()
        self.clear_gradient()
        return super()._load_from_state_dict(*args, **kwargs)

    def _capture_gradient(self, gradient):
        # A shared encoder can materialize the same effective weight multiple
        # times in one minibatch. Its physical gradient is the SUM, not the
        # norm of a concatenation of individual uses.
        gradient = gradient.detach()
        if self._effective_gradient is None:
            self._effective_gradient = gradient.clone()
        else:
            self._effective_gradient.add_(gradient)

    def forward(self, original):
        cache_key = tuple((id(tensor), tensor._version, tensor.device, tensor.dtype)
                          for tensor in (original, self.left_coordinates, self.right_coordinates))
        if not torch.is_grad_enabled() and cache_key == self._cached_key:
            return self._cached_weight
        weight = bilateral_cayley(original.detach(), self.left_coordinates, self.right_coordinates,
                                  self.left_indices, self.right_indices)
        if torch.is_grad_enabled():
            if weight.requires_grad:
                weight.register_hook(self._capture_gradient)
        else:
            self._cached_weight = weight
            self._cached_key = cache_key
        return weight


class CayleyController:
    """Expose parameterization state and raw effective-weight gradients."""

    def __init__(self, network, named_weights):
        self.network = network
        self.named_weights = named_weights

    def begin_minibatch(self):
        """Call before the differentiable minibatch forwards (not after them)."""
        for _, weight in self.named_weights:
            weight.clear_gradient()

    def clear_cache(self):
        for _, weight in self.named_weights:
            weight.clear_cache()

    def coordinate_parameters(self):
        for _, weight in self.named_weights:
            yield weight.left_coordinates
            yield weight.right_coordinates

    def named_effective_gradients(self):
        """Yield physical-weight gradients from the latest backward pass.

        These are diagnostic gradients before the benchmark's ordinary
        coordinate/head/bias gradient clipping. No optimizer behavior is
        changed here.
        """
        for name, weight in self.named_weights:
            yield name, weight._effective_gradient


def install_cayley(network):
    """Freeze initialized hidden W0 and install dense bilateral factors once.

    Selection follows the same structural hidden-layer rules as Pion, while
    leaving policy/value output weights and all biases as ordinary parameters.
    Both aliases of a shared hidden parameter receive the same parametrization.
    """
    existing = getattr(network, '_cayley_controller', None)
    if existing is not None:
        return existing
    selected = pion_named_weights(network)
    if not selected:
        raise ValueError('No hidden Linear/Conv2d weights were found for Cayley')
    selected_by_id = {id(parameter): (name, parameter) for name, parameter in selected}
    modules = []
    for _, module in network.named_modules():
        if isinstance(module, (nn.Linear, nn.Conv2d)) and id(module.weight) in selected_by_id:
            if parametrize.is_parametrized(module, 'weight'):
                raise ValueError('Cayley cannot be stacked on an existing weight parametrization')
            modules.append((module, id(module.weight)))
    parameterizations = {identity: CayleyWeight(parameter)
                         for identity, (_, parameter) in selected_by_id.items()}
    for _, parameter in selected:
        parameter.requires_grad_(False)
    for module, identity in modules:
        # Shape is guaranteed by bilateral_cayley. Avoid full dense solves
        # during registration's consistency checks.
        parametrize.register_parametrization(module, 'weight', parameterizations[identity], unsafe=True)
    controller = CayleyController(network, [(name, parameterizations[id(parameter)])
                                           for name, parameter in selected])
    network._cayley_controller = controller
    return controller


def cayley_parameter_groups(network, lr, cayley_lr=None):
    """Parameter groups for the existing benchmark optimizer, with LR metadata.

    This function does not choose a different update rule: callers pass the
    groups to the same Adam/AdamW (or other benchmark optimizer) used for PPO.
    """
    cayley_lr = lr if cayley_lr is None else cayley_lr
    if any(not math.isfinite(value) or value < 0 for value in (lr, cayley_lr)):
        raise ValueError('Cayley and PPO learning rates must be finite and non-negative')
    controller = install_cayley(network)
    coordinates = list(controller.coordinate_parameters())
    coordinate_ids = {id(parameter) for parameter in coordinates}
    others = [(name, parameter) for name, parameter in network.named_parameters()
              if parameter.requires_grad and id(parameter) not in coordinate_ids]
    names = [f'{name}.{side}_coordinates' for name, _ in controller.named_weights
             for side in ('left', 'right')]
    groups = [dict(params=coordinates, param_names=names, lr=cayley_lr, initial_lr=cayley_lr)]
    if others:
        groups.append(dict(params=[parameter for _, parameter in others],
                           param_names=[name for name, _ in others], lr=lr, initial_lr=lr))
    return groups
