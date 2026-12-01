"""Lightweight names for Pion initialization CLI and serialized settings."""

PION_INITIALIZATIONS = (
    'benchmark', 'xavier_normal', 'xavier_uniform',
    'kaiming_normal', 'kaiming_uniform', 'gaussian',
    'normalized_gaussian', 'uniform', 'normalized_uniform', 'orthogonal', 'identity',
)
PION_INITIALIZATION_ALIASES = {'uniform_spectrum': 'orthogonal'}


def canonicalize_pion_initialization(mode):
    """Resolve compatibility names without duplicating experiment candidates."""
    if isinstance(mode, str):
        canonical = PION_INITIALIZATION_ALIASES.get(mode, mode)
        if canonical in PION_INITIALIZATIONS:
            return canonical
    raise ValueError('pion_init must be one of ' + ', '.join(PION_INITIALIZATIONS))
