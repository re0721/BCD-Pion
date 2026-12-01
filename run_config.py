"""Save resolved experiment settings without importing benchmark libraries."""

import argparse
from collections.abc import Mapping
import json
import os
from pathlib import Path
import sys
import tempfile


EFFECTIVE_AGENT_FIELDS = (
    'learning_rate', 'num_envs', 'rollout_num_steps', 'batch_size',
    'num_minibatches', 'minibatch_size', 'update_epochs', 'gamma', 'gae_lambda',
    'norm_adv', 'advantage_normalization_scope', 'clip_coef', 'clip_vloss', 'ent_coef', 'vf_coef',
    'max_grad_norm', 'target_kl', 'device', 'seed', 'network_type',
    'net_width', 'net_activation', 'weight_init', 'init_gain', 'layer_norm',
    'layer_norm_no_params', 'add_diag_layer', 'input_scale',
    'learnable_input_scale', 'weight_decay', 'tuned_adam', 'adam_rms',
    'adam_rms_constant', 'hyperball', 'rpo_alpha',
    'parseval_reg', 'parseval_norm', 'parseval_num_groups', 'iso_reg',
    'spectral_reg', 'spectral_reg_k', 'spectral_reg_power_iterations',
    'init_spectrum_reg',
    'cbp_replacement_rate', 'cbp_maturity_threshold', 'cbp_decay_rate',
    'redo_threshold', 'redo_period', 'intervention_samples', 'perturb',
    'perturb_dist', 'regen', 'regen_wasserstein',
    'pion', 'pion_rms_constant', 'pion_exponential', 'pion_init',
    'pion_init_gain', 'pion_init_std', 'pion_initialization', 'pion_mode',
    'pion_norm_mode', 'pion_rho',
    'pion_spectrum_mode', 'pion_sigma_min', 'pion_sigma_max',
    'bcd_pion', 'bcd_mode', 'bcd_couple', 'bcd_sigma_min', 'bcd_sigma_max',
    'bcd_spectrum_lr', 'bcd_spectrum_every', 'bcd_rho_max', 'bcd_couple_lr', 'bcd_couple_every',
)


def _json_value(value):
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, argparse.Namespace):
        return _json_value(vars(value))
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    # A device/dtype is configuration, not model state. Scalar NumPy/Torch
    # values can also occur in optimizer settings; never dump full tensors.
    if type(value).__name__ in ('device', 'dtype'):
        return str(value)
    if getattr(value, 'ndim', None) == 0 and callable(getattr(value, 'item', None)):
        return _json_value(value.item())
    raise TypeError(f'Unsupported configuration value: {type(value).__name__}')


def _parameter_configuration(parameters):
    return {
        key: value for key, value in parameters.items()
        if not (key == 'env' and not isinstance(value, (str, type(None))))
    }


def save_run_configuration(
    save_path, save_tag, *, args, agent, agent_parameters, env_parameters,
    resolved_hyperparameters, run_seed, experiment_id, experiment_label,
    command_line=None,
):
    """Write startup-effective settings, not final weights or annealed LR.

    Read-only with respect to the agent and input dictionaries. The snapshot
    records actual constructor-derived sizes and optimizer settings alongside
    the parsed CLI values. It does not alter RNG or optimizer state.
    """
    if not save_tag or save_tag in ('.', '..') or '/' in save_tag or '\\' in save_tag:
        raise ValueError('save_tag must be a filename component')
    arguments = dict(vars(args) if isinstance(args, argparse.Namespace) else args)
    effective = {
        name: getattr(agent, name)
        for name in EFFECTIVE_AGENT_FIELDS if hasattr(agent, name)
    }
    if getattr(agent, 'cayley', False):
        effective.update({name: getattr(agent, name) for name in (
            'cayley', 'cayley_learning_rate', 'cayley_init', 'cayley_init_gain',
            'cayley_init_std', 'cayley_initialization',
        ) if hasattr(agent, name)})
    effective['advantage_normalization_scope'] = (
        getattr(agent, 'advantage_normalization_scope', 'minibatch')
        if getattr(agent, 'norm_adv', False) else 'disabled'
    )
    model = agent.agent_networks
    network_type = getattr(model, 'network_type', effective.get('network_type'))
    activation = getattr(model, 'activation', effective.get('net_activation'))
    # These encoders use functional ReLUs regardless of a generic MLP option.
    if network_type in ('impala', 'atari'):
        activation = 'relu'
    effective['net_activation'] = activation
    encoder = getattr(model, f'{network_type}_encoder', None)
    encoder_widths = (
        [module.out_features for module in encoder.modules() if hasattr(module, 'out_features')]
        if encoder is not None else []
    )
    network = {
        'class': type(model).__name__,
        'network_type': network_type,
        'hidden_activation': activation,
        'encoder_fc_width': encoder_widths[-1] if encoder_widths else None,
        'parameter_count': sum(parameter.numel() for parameter in model.parameters()),
        'trainable_parameter_count': sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
        'structure': str(model),
    }
    optimizer = {
        'class': type(agent.optimizer).__name__,
        'param_groups': [
            {key: value for key, value in group.items() if key != 'params'}
            for group in agent.optimizer.param_groups
        ],
    }
    resolved = dict(resolved_hyperparameters)
    resolved.update(effective)
    payload = _json_value({
        'schema_version': 1,
        'configuration_stage': 'resolved_before_training',
        'base_seed': arguments.get('seed'),
        'run_seed': int(run_seed),
        'repeat_idx': arguments.get('repeat_idx'),
        'env': arguments.get('env'),
        'algo': arguments.get('algorithm'),
        'experiment_id': experiment_id,
        'experiment_label': experiment_label,
        'command_line': list(command_line) if command_line is not None else [sys.executable, *sys.argv],
        'args': arguments,
        'resolved_hyperparameters': resolved,
        'agent_parameters': _parameter_configuration(agent_parameters),
        'env_parameters': _parameter_configuration(env_parameters),
        'effective_agent': effective,
        'optimizer': optimizer,
        'network': network,
    })
    # Serialize before touching an existing snapshot so validation failures
    # cannot replace it with a partial file.
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    directory = Path(save_path)
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f'config_{save_tag}.json'
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='w', encoding='utf-8', dir=directory,
            prefix=f'.config_{save_tag}.', suffix='.tmp', delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(serialized + '\n')
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return destination
