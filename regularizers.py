"""Plasticity-preserving regularizers used by the PPO agent.

The implementations follow the objectives from:

* Preserving Plasticity in Continual Learning via Dynamical Isometry
* Learning Continually by Spectral Regularization

Both methods expose differentiable penalties for the existing optimizer.
Spectral regularization uses the paper objective with persistent, normalized
power iteration. It is not a reproduction of unavailable author source code.
"""

from collections.abc import Iterable

import torch
import torch.nn as nn


def _as_module_tuple(modules):
    if isinstance(modules, nn.Module):
        return (modules,)
    if not isinstance(modules, Iterable):
        raise TypeError("modules must be an nn.Module or an iterable of modules")
    return tuple(modules)


def _iter_unique_trainable_parameters(modules):
    """Yield each trainable parameter once, even if modules share weights."""
    seen = set()
    for module in _as_module_tuple(modules):
        for name, parameter in module.named_parameters():
            parameter_id = id(parameter)
            if parameter.requires_grad and parameter_id not in seen:
                seen.add(parameter_id)
                yield name, parameter


def _is_multiplicative_parameter(name):
    leaf_name = name.rsplit(".", 1)[-1]
    return leaf_name in {"weight", "scale"}


def _matrix_view(parameter):
    """Flatten a linear or convolutional operator to [out, in]."""
    return parameter.reshape(parameter.shape[0], -1)


def isometry_penalty(modules):
    """Return the shape-aware Gram-deviation penalty from Eq. (16).

    Tall matrices use ``W.T @ W - I`` and wide matrices use
    ``W @ W.T - I``. One-dimensional multiplicative parameters are treated
    as diagonal operators. Additive biases are intentionally excluded.
    """
    total = None
    for name, parameter in _iter_unique_trainable_parameters(modules):
        if not _is_multiplicative_parameter(name):
            continue

        if parameter.ndim == 1:
            term = (parameter.square() - 1.0).square().sum()
        elif parameter.ndim >= 2:
            weight = _matrix_view(parameter)
            rows, columns = weight.shape
            if rows >= columns:
                gram = weight.transpose(0, 1).matmul(weight)
                identity = torch.eye(columns, device=weight.device, dtype=weight.dtype)
            else:
                gram = weight.matmul(weight.transpose(0, 1))
                identity = torch.eye(rows, device=weight.device, dtype=weight.dtype)
            term = (gram - identity).square().sum()
        else:
            continue

        total = term if total is None else total + term

    if total is None:
        return torch.zeros(())
    return total


class SpectralRegularizer:
    """Paper-oriented spectral objective with k=2 and one tracking iteration.

    Matrix weights (including flattened convolutions) use (sigma**2 - 1)**2;
    diagonal/normalization scales use sum((scale - 1)**2) per Appendix A.7, and
    additive biases use ||b||_2**4. Shared trainable parameters are counted once.

    Singular directions are initialized with up to 100 normalized iterations
    (early stopping after 15) and then retained across loss evaluations. Each
    subsequent call performs one left/right iteration and reads out u.T @ W @ v.
    This is still an approximation, as allowed by the paper, not exact SVD or a
    claim to match an independently verified implementation by the authors.

    This object does not own/register model parameters. Save its direction-only
    state_dict separately from model weights; call reset_state after replacing
    weights without restoring a corresponding direction state.
    """

    STATE_VERSION = 2

    def __init__(self, modules, exponent=2, power_iterations=1):
        if exponent != 2:
            raise ValueError("the paper experiment setting uses spectral exponent k=2")
        if power_iterations != 1:
            raise ValueError("spectral regularization uses one tracking power iteration")
        self.modules = _as_module_tuple(modules)
        self.exponent = exponent
        self.power_iterations = power_iterations
        self._directions = {}

    def _parameters(self):
        """Stable checkpoint keys, with module-aware normalization semantics."""
        normalizations = (
            nn.LayerNorm, nn.GroupNorm, nn.modules.batchnorm._NormBase,
        )
        if hasattr(nn, "RMSNorm"):
            normalizations += (nn.RMSNorm,)
        seen = set()
        for root_index, root in enumerate(self.modules):
            for module_name, module in root.named_modules():
                for name, parameter in module.named_parameters(recurse=False):
                    if not parameter.requires_grad or id(parameter) in seen:
                        continue
                    if name == "bias":
                        kind = "bias"
                    elif name in {"weight", "scale"}:
                        is_scale = (
                            name == "scale" or parameter.ndim <= 1
                            or isinstance(module, normalizations)
                        )
                        kind = "scale" if is_scale else "matrix"
                    else:
                        continue
                    seen.add(id(parameter))
                    key = f"{root_index}.{module_name + '.' if module_name else ''}{name}"
                    yield key, parameter, kind

    @staticmethod
    def _work_parameter(parameter):
        # Compute norms/directions in fp32 for half precision model weights.
        return parameter.float() if parameter.dtype in (torch.float16, torch.bfloat16) else parameter

    @staticmethod
    def _unit(vector):
        # Also handle checkpoint vectors at very large or very small scales.
        tiny = torch.finfo(vector.dtype).tiny
        scaled = vector / vector.abs().amax().clamp_min(tiny)
        return scaled / torch.linalg.vector_norm(scaled).clamp_min(tiny)

    @classmethod
    def _power_step(cls, matrix, u, v):
        left = matrix.mv(v)
        if not torch.any(left):
            # A reset can put the old direction in the new matrix nullspace.
            # Recover from a nonzero column without repeatedly drawing noise.
            column = matrix.abs().argmax().remainder(matrix.shape[1])
            v = torch.zeros_like(v)
            v[column] = 1
            left = matrix.mv(v)
        u = cls._unit(left)
        v = cls._unit(matrix.T.mv(u))
        return u, v

    def _matrix_penalty(self, key, parameter):
        weight = _matrix_view(self._work_parameter(parameter))
        rows, columns = weight.shape
        with torch.no_grad():
            magnitude = weight.detach().abs().amax()
            # Rescaling only the direction calculation prevents tiny weights
            # from underflowing during repeated products. The loss uses W itself.
            matrix = weight.detach() / magnitude.clamp_min(torch.finfo(weight.dtype).tiny)
            state = self._directions.get(key)
            initialize = state is None or tuple(state["shape"]) != tuple(parameter.shape)
            if initialize:
                u = self._unit(torch.randn(rows, device=weight.device, dtype=weight.dtype))
                v = self._unit(torch.randn(columns, device=weight.device, dtype=weight.dtype))
            else:
                u = self._unit(state["u"].to(device=weight.device, dtype=weight.dtype))
                v = self._unit(state["v"].to(device=weight.device, dtype=weight.dtype))
            if magnitude > 0:
                previous = None
                for iteration in range(100 if initialize else self.power_iterations):
                    u, v = self._power_step(matrix, u, v)
                    if initialize:
                        estimate = torch.dot(u, matrix.mv(v)).abs()
                        if iteration >= 14 and previous is not None and torch.isclose(
                            estimate, previous, rtol=1e-6, atol=0
                        ):
                            break
                        previous = estimate
            self._directions[key] = {
                "shape": tuple(parameter.shape), "u": u.detach(), "v": v.detach(),
            }
            # Separate from cache so subsequent calls/load_state_dict cannot
            # mutate tensors retained by an outstanding autograd graph.
            u, v = u.clone(), v.clone()
        sigma = torch.dot(u, weight.mv(v))
        return (sigma.square() - 1.0).square()

    def __call__(self):
        total = None
        for key, parameter, kind in self._parameters():
            if kind == "matrix":
                term = self._matrix_penalty(key, parameter)
            else:
                value = self._work_parameter(parameter)
                if kind == "scale":
                    term = (value - 1.0).square().sum()
                else:
                    term = value.square().sum().square()
            total = term if total is None else total + term
        if total is None:
            for module in self.modules:
                for parameter in module.parameters():
                    return self._work_parameter(parameter).new_zeros(())
            return torch.zeros(())
        return total

    def reset_state(self):
        """Reinitialize directions lazily after loading unrelated model weights."""
        self._directions.clear()

    def state_dict(self):
        """Return independent direction tensors only, with no model parameters."""
        active = {key: tuple(p.shape) for key, p, kind in self._parameters() if kind == "matrix"}
        return {
            "version": self.STATE_VERSION,
            "directions": {
                key: {"shape": tuple(state["shape"]),
                      "u": state["u"].detach().clone(),
                      "v": state["v"].detach().clone()}
                for key, state in self._directions.items()
                if active.get(key) == tuple(state["shape"])
            },
        }

    def load_state_dict(self, state_dict):
        """Restore matching directions; map them to current device/dtype on use.

        Restore the model first. Missing keys are valid for lazily initialized
        layers; unknown keys, incompatible shapes or invalid vectors are errors.
        Validation completes before replacing current state.
        """
        if state_dict.get("version") != self.STATE_VERSION:
            raise ValueError("unsupported spectral direction-state version")
        parameters = {key: p for key, p, kind in self._parameters() if kind == "matrix"}
        restored = {}
        for key, state in state_dict["directions"].items():
            if key not in parameters or tuple(state["shape"]) != tuple(parameters[key].shape):
                raise ValueError(f"spectral direction state does not match parameter {key}")
            matrix = _matrix_view(parameters[key])
            vectors = {}
            for name, size in (("u", matrix.shape[0]), ("v", matrix.shape[1])):
                vector = state[name]
                if (not isinstance(vector, torch.Tensor) or not vector.is_floating_point()
                        or vector.shape != (size,) or not torch.isfinite(vector).all()
                        or not torch.any(vector)):
                    raise ValueError(f"invalid spectral {name} direction for {key}")
                vectors[name] = self._unit(self._work_parameter(vector.detach().clone()))
            restored[key] = {"shape": tuple(state["shape"]), **vectors}
        self._directions = restored


class InitSpectrumRegularizer:
    """Anchor each hidden weight's singular-value spectrum to its initial spectrum.

    For each matrix weight W the penalty is ||svdvals(W) - svdvals(W_0)||_F^2,
    where W_0 is the weight at initialization (frozen at construction). Unlike
    Parseval/ISO, which flatten the spectrum toward a scaled identity, this keeps
    the spectrum close to the random initialization's spectrum, preserving its
    shape. Full singular values come from torch.linalg.svdvals on each loss
    evaluation; the initial spectrum is stored as detached buffers.

    This object does not own/register model parameters. Save its init-spectrum
    state_dict separately from model weights; call reset_state after replacing
    weights without restoring a corresponding init-spectrum state.
    """

    STATE_VERSION = 1

    def __init__(self, modules):
        self.modules = _as_module_tuple(modules)
        self._init_sigma = {}
        for key, parameter, kind in self._parameters():
            if kind == 'matrix':
                matrix = _matrix_view(self._fp32(parameter.detach()))
                self._init_sigma[key] = torch.linalg.svdvals(matrix)

    def _parameters(self):
        normalizations = (
            nn.LayerNorm, nn.GroupNorm, nn.modules.batchnorm._NormBase,
        )
        if hasattr(nn, "RMSNorm"):
            normalizations += (nn.RMSNorm,)
        seen = set()
        for root_index, root in enumerate(self.modules):
            for module_name, module in root.named_modules():
                for name, parameter in module.named_parameters(recurse=False):
                    if not parameter.requires_grad or id(parameter) in seen:
                        continue
                    if name == "bias":
                        kind = "bias"
                    elif name in {"weight", "scale"}:
                        is_scale = (
                            name == "scale" or parameter.ndim <= 1
                            or isinstance(module, normalizations)
                        )
                        kind = "scale" if is_scale else "matrix"
                    else:
                        continue
                    seen.add(id(parameter))
                    key = f"{root_index}.{module_name + '.' if module_name else ''}{name}"
                    yield key, parameter, kind

    @staticmethod
    def _fp32(parameter):
        return parameter.float() if parameter.dtype in (torch.float16, torch.bfloat16) else parameter

    def __call__(self):
        total = None
        for key, parameter, kind in self._parameters():
            if kind != 'matrix':
                continue
            matrix = _matrix_view(self._fp32(parameter))
            sigma = torch.linalg.svdvals(matrix)
            sigma0 = self._init_sigma[key].to(device=matrix.device, dtype=matrix.dtype)
            term = (sigma - sigma0).square().sum()
            total = term if total is None else total + term
        if total is None:
            for module in self.modules:
                for parameter in module.parameters():
                    return self._fp32(parameter).new_zeros(())
            return torch.zeros(())
        return total

    def reset_state(self):
        self._init_sigma.clear()

    def state_dict(self):
        return {
            "version": self.STATE_VERSION,
            "init_sigma": {
                key: sigma.detach().clone()
                for key, sigma in self._init_sigma.items()
            },
        }

    def load_state_dict(self, state_dict):
        if state_dict.get("version") != self.STATE_VERSION:
            raise ValueError("unsupported init-spectrum state version")
        self._init_sigma = {
            key: sigma.detach().clone()
            for key, sigma in state_dict["init_sigma"].items()
        }
