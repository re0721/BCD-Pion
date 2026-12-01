"""Five fixed Polar Express iterations for Pion's two rotation proposals.

Each side approximates the polar factor of I + scaled_skew using the first
five polynomials from Amsel et al., Algorithm 1:
https://arxiv.org/html/2505.16932v3
https://github.com/NoahAmsel/PolarExpress (MIT license).

There is no convergence check or refinement. FP32 computation is retained;
FP64 inputs stay FP64 for numerical references. Five iterations need not
produce orthogonal factors or agree with the matrix exponential near zero.
"""

import torch


POLAR_EXPRESS_STEPS = 5
POLAR_EXPRESS_COEFFICIENTS = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
    (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
    (1.875, -1.25, 0.375),
)


@torch.no_grad()
def _polar_express_block(matrix, full_dimension):
    """Evaluate five full-dimension polynomials in a block and its complement.

    The full proposal is Q matrix Q.T + (I-Q Q.T). Its squared Frobenius
    norm is ||matrix||F^2 + (full_dimension - block_dimension). The scalar
    complement must follow the same polynomials; it is not generally one
    after a fixed number of iterations.
    """
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not matrix.numel():
        raise ValueError('Pion Polar Express requires a nonempty square matrix')
    if matrix.dtype not in (torch.float32, torch.float64):
        raise ValueError('Pion Polar Express requires float32 or float64 work precision')
    complement_dimension = full_dimension - matrix.shape[0]
    if complement_dimension < 0:
        raise ValueError('Full rotation dimension cannot be smaller than its reduced block')
    normalizer = (matrix.square().sum() + complement_dimension).sqrt() * 1.01 + 1e-7
    x = matrix / normalizer
    rho = normalizer.reciprocal() if complement_dimension else None
    for a, b, c in POLAR_EXPRESS_COEFFICIENTS[:POLAR_EXPRESS_STEPS]:
        a, b, c = a / 1.01, b / 1.01**3, c / 1.01**5
        gram = x @ x.T
        x = a * x + (b * gram + (c * gram) @ gram) @ x
        if rho is not None:
            scalar_gram = rho.square()
            rho = a * rho + (b * scalar_gram + (c * scalar_gram) * scalar_gram) * rho
    return x, rho


@torch.no_grad()
def polar_express_factor(matrix):
    """Return the five-iteration approximation in the input work dtype."""
    # Shape/type validation is shared with the reduced-block implementation.
    dimension = matrix.shape[0] if matrix.ndim else 0
    result, _ = _polar_express_block(matrix, dimension)
    return result


@torch.no_grad()
def polar_express_action(w, g, eta, x, *, left):
    """Apply the full-dimension five-step map on one side of x.

    A's range is contained in span([W,G]) on the left, or its transposed
    span on the right. QR reduces the nontrivial block without discarding
    directions. Full-dimension normalization and the scalar complement keep
    the finite polynomial equivalent to the unreduced map in exact arithmetic.
    """
    rows, columns = w.shape
    dimension, other = (rows, columns) if left else (columns, rows)
    if dimension <= 2 * other:
        product = w @ g.T if left else g.T @ w
        b = eta * (product - product.T)
        identity = torch.eye(dimension, dtype=w.dtype, device=w.device)
        delta = polar_express_factor(identity + b) - identity
        return x + delta @ x if left else x + x @ delta

    z = torch.cat((w, g), dim=1) if left else torch.cat((w.T, g.T), dim=1)
    q, _ = torch.linalg.qr(z, mode='reduced')
    # Project ORIGINAL W/G to avoid inventing skew directions from QR's
    # separate R blocks when W and G have linearly dependent columns.
    if left:
        qw, qg = q.T @ w, q.T @ g
        product = qw @ qg.T
    else:
        wq, gq = w @ q, g @ q
        product = gq.T @ wq
    b = eta * (product - product.T)
    identity = torch.eye(b.shape[0], dtype=w.dtype, device=w.device)
    block, rho = _polar_express_block(identity + b, dimension)
    delta = block - rho * identity
    if left:
        return rho * x + q @ (delta @ (q.T @ x))
    return rho * x + ((x @ q) @ delta) @ q.T
