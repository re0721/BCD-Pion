"""NumPy diagnostics for weight matrices and sampled activation matrices.

The ranks measure different things: numerical rank counts singular values above
an absolute cutoff, entropy effective rank uses singular-value probabilities,
stable rank uses squared singular values, and the two cumulative ranks use
singular-value mass and energy respectively. These functions never mutate input.
"""

from __future__ import annotations

import math
from numbers import Integral

import numpy as np


DEFAULT_RANK_RTOL = 1e-6
DEFAULT_RANK_ATOL = 0.0
DEFAULT_MASS_THRESHOLD = 0.99


def _finite_float(value, name, *, lower=0.0, upper=None, lower_inclusive=True):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite real number")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a finite real number") from error
    valid_lower = result >= lower if lower_inclusive else result > lower
    if not math.isfinite(result) or not valid_lower or (
        upper is not None and result > upper
    ):
        interval = f"{'[' if lower_inclusive else '('}{lower}, {upper if upper is not None else 'inf'})"
        raise ValueError(f"{name} must be finite and in {interval}")
    return result


def _matrix_values(matrix, name):
    raw = np.asarray(matrix)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must contain real values")
    try:
        values = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a two-dimensional real matrix") from error
    if values.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional real matrix")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain only finite values")
    return values


def _validated_shape(shape):
    try:
        dimensions = tuple(shape)
    except TypeError as error:
        raise ValueError("shape must contain two nonnegative integer dimensions") from error
    if len(dimensions) != 2 or any(
        isinstance(dimension, (bool, np.bool_))
        or not isinstance(dimension, Integral)
        or dimension < 0
        for dimension in dimensions
    ):
        raise ValueError("shape must contain two nonnegative integer dimensions")
    return tuple(int(dimension) for dimension in dimensions)


def _cumulative_rank(probabilities, threshold):
    if probabilities.size == 0:
        return 0
    if threshold == 1.0:
        return int(probabilities.size)
    cumulative = np.cumsum(probabilities)
    # Sum rounding must not turn a requested 100% into rank_upper_bound + 1.
    cumulative[-1] = 1.0
    return int(np.searchsorted(cumulative, threshold, side="left") + 1)


def spectrum_diagnostics(
    singular_values,
    shape,
    rank_rtol=DEFAULT_RANK_RTOL,
    rank_atol=DEFAULT_RANK_ATOL,
    mass_threshold=DEFAULT_MASS_THRESHOLD,
):
    """Diagnose a complete thin spectrum without reconstructing its matrix.

    ``shape`` is the original matrix shape and the spectrum must have exactly
    ``min(shape)`` entries, including zeros. Input order is unrestricted; a
    sorted copy is returned. Numerical rank uses ``s > max(atol, rtol*smax)``.
    The full condition number is infinite when this criterion declares rank
    deficiency; ``condition_number_nonzero`` considers only retained values.

    ``mass_rank`` and ``energy_rank`` use the supplied ``mass_threshold``.
    Their ``*_99`` counterparts always use 0.99, even if the supplied threshold
    changes. Entropy/stable/cumulative ranks use the full unthresholded spectrum.
    Empty and all-zero spectra have all five kinds of rank equal to zero.
    """
    dimensions = _validated_shape(shape)
    rtol = _finite_float(rank_rtol, "rank_rtol")
    atol = _finite_float(rank_atol, "rank_atol")
    threshold = _finite_float(
        mass_threshold, "mass_threshold", upper=1.0, lower_inclusive=False
    )
    raw = np.asarray(singular_values)
    if np.iscomplexobj(raw):
        raise ValueError("singular_values must be real and nonnegative")
    try:
        spectrum = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("singular_values must be a finite nonnegative vector") from error
    if spectrum.ndim != 1 or spectrum.size != min(dimensions):
        raise ValueError("singular_values must contain the complete thin spectrum of shape")
    if not np.isfinite(spectrum).all() or np.any(spectrum < 0):
        raise ValueError("singular_values must be finite and nonnegative")
    spectrum = np.sort(spectrum)[::-1].copy()
    upper_bound = min(dimensions)
    maximum = float(spectrum[0]) if spectrum.size else 0.0
    # A user cutoff larger than the entire floating-point range retains none.
    with np.errstate(over="ignore"):
        cutoff = max(atol, float(np.float64(rtol) * maximum))
    retained = spectrum[spectrum > cutoff]
    numerical_rank = int(retained.size)
    is_zero = maximum == 0.0
    is_rank_deficient = numerical_rank < upper_bound

    effective_rank = stable_rank = 0.0
    mass_rank = energy_rank = mass_rank_99 = energy_rank_99 = 0
    if not is_zero:
        # Relative values avoid overflow/underflow in sum(s) and sum(s**2).
        relative = spectrum / maximum
        positive = relative[relative > 0.0]
        mass = positive / positive.sum()
        energy = positive * positive
        stable_rank = float(energy.sum())
        energy /= stable_rank
        effective_rank = float(np.exp(-np.sum(mass * np.log(mass))))
        mass_rank = _cumulative_rank(mass, threshold)
        energy_rank = _cumulative_rank(energy, threshold)
        if threshold == 1.0:
            mass_rank = energy_rank = int(np.count_nonzero(spectrum))
        mass_rank_99 = _cumulative_rank(mass, 0.99)
        energy_rank_99 = _cumulative_rank(energy, 0.99)

    condition_number = math.inf
    condition_number_nonzero = math.inf
    if retained.size:
        with np.errstate(over="ignore", divide="ignore"):
            condition_number_nonzero = float(retained[0] / retained[-1])
        if not is_rank_deficient and not is_zero:
            condition_number = condition_number_nonzero

    return {
        "shape": dimensions,
        "num_rows": dimensions[0],
        "num_cols": dimensions[1],
        "rank_upper_bound": upper_bound,
        "singular_values": spectrum,
        "rank_rtol": rtol,
        "rank_atol": atol,
        "numerical_rank_threshold": cutoff,
        "numerical_rank_comparison": "singular_value > max(rank_atol, rank_rtol * sigma_max)",
        "numerical_rank": numerical_rank,
        "effective_rank_entropy": effective_rank,
        "stable_rank": stable_rank,
        "mass_threshold": threshold,
        "energy_threshold": threshold,
        "mass_rank": mass_rank,
        "energy_rank": energy_rank,
        "mass_rank_99": mass_rank_99,
        "energy_rank_99": energy_rank_99,
        "condition_number": condition_number,
        "condition_number_nonzero": condition_number_nonzero,
        "is_rank_deficient": is_rank_deficient,
        "is_zero_matrix": is_zero,
    }


def matrix_diagnostics(
    matrix,
    rank_rtol=DEFAULT_RANK_RTOL,
    rank_atol=DEFAULT_RANK_ATOL,
    mass_threshold=DEFAULT_MASS_THRESHOLD,
):
    """Compute float64 SVD diagnostics for a two-dimensional real matrix."""
    values = _matrix_values(matrix, "matrix")
    spectrum = np.linalg.svd(values, full_matrices=False, compute_uv=False)
    return spectrum_diagnostics(
        spectrum, values.shape, rank_rtol, rank_atol, mass_threshold
    )


def feature_diagnostics(
    features,
    dormant_threshold=0.01,
    saturation_threshold=0.99,
    activation="tanh",
    rank_rtol=DEFAULT_RANK_RTOL,
    rank_atol=DEFAULT_RANK_ATOL,
    mass_threshold=DEFAULT_MASS_THRESHOLD,
):
    """Diagnose an activation matrix with rows=samples and columns=neurons.

    A neuron's normalized activity is its mean absolute activation divided by
    the average of that quantity across neurons. A zero-activity layer gets
    zero normalized activities. A neuron is dormant when its score is less than
    or equal to ``dormant_threshold``. Standard deviations use ``ddof=0``.

    For tanh, saturation means ``abs(a) >= saturation_threshold`` and the mean
    local derivative is ``mean(1-a**2)``. Other activations have no saturation or
    derivative estimate here; large ReLU outputs are not saturation evidence.
    The caller supplies post-activation values and their correct activation.
    """
    values = _matrix_values(features, "features")
    if min(values.shape) == 0:
        raise ValueError("features must contain at least one sample and one neuron")
    dormant_cutoff = _finite_float(dormant_threshold, "dormant_threshold")
    saturation_cutoff = _finite_float(
        saturation_threshold, "saturation_threshold", upper=1.0,
        lower_inclusive=False,
    )
    if not isinstance(activation, str) or not activation.strip():
        raise ValueError("activation must be a nonempty name")
    activation_name = activation.strip().lower()

    # Subtract a reference row before the mean. This is algebraically F-Fmean,
    # but gives exactly zero for identical rows such as repeated decimal 0.1.
    offsets = values - values[0]
    offset_mean = offsets.mean(axis=0)
    means = values[0] + offset_mean
    centered_values = offsets - offset_mean
    mean_absolute = np.abs(values).mean(axis=0)
    layer_mean_activity = float(mean_absolute.mean())
    normalized_activity = (
        mean_absolute / layer_mean_activity
        if layer_mean_activity > 0.0 else np.zeros(values.shape[1], dtype=np.float64)
    )
    activation_metrics = {
        "activation": activation_name,
        "num_samples": int(values.shape[0]),
        "num_neurons": int(values.shape[1]),
        "mean_abs_per_neuron": mean_absolute,
        "mean_per_neuron": means,
        "std_per_neuron": centered_values.std(axis=0, ddof=0),
        "std_ddof": 0,
        "normalized_activity": normalized_activity,
        "mean_abs_activation": layer_mean_activity,
        "dormant_ratio": float(np.mean(normalized_activity <= dormant_cutoff)),
        "dormant_threshold": dormant_cutoff,
        "dormant_comparison": "normalized_activity <= dormant_threshold",
        "saturation_threshold": saturation_cutoff,
        "saturation_applicable": activation_name == "tanh",
        "saturation_fraction_per_neuron": None,
        "saturation_fraction": None,
    }
    if activation_name == "tanh":
        if np.any(np.abs(values) > 1.0):
            raise ValueError("tanh features must be post-activation values in [-1, 1]")
        saturated = np.abs(values) >= saturation_cutoff
        activation_metrics.update({
            "saturation_fraction_per_neuron": saturated.mean(axis=0),
            "saturation_fraction": float(saturated.mean()),
            "saturation_comparison": "abs(activation) >= saturation_threshold",
            "mean_activation_derivative_per_neuron": (1.0 - values * values).mean(axis=0),
            "mean_activation_derivative": float((1.0 - values * values).mean()),
        })
    return {
        "raw": {
            **matrix_diagnostics(values, rank_rtol, rank_atol, mass_threshold),
            "structural_rank_upper_bound": min(values.shape),
        },
        "centered": {
            **matrix_diagnostics(centered_values, rank_rtol, rank_atol, mass_threshold),
            "structural_rank_upper_bound": min(values.shape[0] - 1, values.shape[1]),
        },
        "activation": activation_metrics,
    }




