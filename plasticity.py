"""Read-only, periodically persisted diagnostics for MetaWorld MLP agents."""

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parametrize

from alignment_protocol import alignment_protocol
from plasticity_metrics import feature_diagnostics, matrix_diagnostics
from utils import DiagLinear, ScaleLayer


PROTOCOL = 'metaworld_plasticity_v1'


def _json_safe(value):
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    return value


def run_metadata(args, *, run_seed, experiment_id, experiment_label):
    """Separate experimental settings from repeat and filesystem identity."""
    excluded = {
        'seed', 'repeat_idx', 'num_repeats', 'number_of_repeats', 'gpu_id',
        'device', 'save_path', 'description', 'experiment_label', 'capture_video',
        'log_interval_seconds', 'save_model_freq',
    }
    settings = {key: value for key, value in vars(args).items() if key not in excluded}
    if str(args.algorithm).lower() != 'cayley':
        # Adding an opt-in method must not change old diagnostic run hashes.
        settings = {key: value for key, value in settings.items()
                    if not key.startswith('cayley')}
    elif settings.get('cayley_learning_rate') is None:
        settings.pop('cayley_learning_rate', None)
    # Include implementation protocols so identical CLI options cannot merge
    # diagnostics from before and after a benchmark semantics correction.
    settings['alignment_protocol'] = alignment_protocol(
        args.env, args.algorithm, norm_adv=getattr(args, 'norm_adv', True),
        pion_exponential=getattr(args, 'pion_exponential', None),
    )
    digest = hashlib.sha256(json.dumps(
        _json_safe(settings), sort_keys=True, allow_nan=False,
    ).encode('utf-8')).hexdigest()
    return {
        'env': args.env, 'algorithm': args.algorithm, 'seed': int(run_seed),
        'repeat_idx': int(args.repeat_idx), 'experiment_id': str(experiment_id),
        'experiment_label': str(experiment_label), 'configuration_sha256': digest,
        'configuration': _json_safe(settings),
    }


@contextmanager
def _read_only_forward(agent):
    """Do not sample actions, mutate recycling statistics, or consume RNG."""
    handlers = agent.cbp_handlers + agent.redo_handlers
    captures = [(handler, handler.capture_enabled) for handler in handlers]
    cpu_rng = torch.get_rng_state()
    numpy_rng, python_rng = np.random.get_state(), random.getstate()
    devices = sorted({p.device.index for p in agent.agent_networks.parameters() if p.is_cuda})
    cuda_rng = {device: torch.cuda.get_rng_state(device) for device in devices}
    try:
        for handler, _ in captures:
            handler.set_capture_enabled(False)
        with torch.no_grad():
            yield
    finally:
        for handler, enabled in captures:
            handler.set_capture_enabled(enabled)
        torch.set_rng_state(cpu_rng)
        for device, state in cuda_rng.items():
            torch.cuda.set_rng_state(state, device)
        np.random.set_state(numpy_rng)
        random.setstate(python_rng)


@torch.no_grad()
def _parameters(agent):
    """Read effective model parameters, excluding reparameterization coordinates.

    A frozen original plus learned coordinates represents one changing physical
    weight. Reporting coordinate distances as Weight Change would make the
    metric incomparable with ordinary PPO and omit the actual hidden weight.
    """
    effective_weights, internal_ids, seen_weights = {}, set(), set()
    for name, module in agent.agent_networks.named_modules():
        if not isinstance(module, (nn.Linear, nn.Conv2d)):
            continue
        if not parametrize.is_parametrized(module, 'weight'):
            continue
        weight_parameters = tuple(module.parametrizations.weight.parameters())
        internal_ids.update(id(parameter) for parameter in weight_parameters)
        original = getattr(module.parametrizations.weight, 'original',
                           module.parametrizations.weight)
        if id(original) in seen_weights:
            continue
        seen_weights.add(id(original))
        if any(parameter.requires_grad for parameter in weight_parameters):
            effective_weights[f'{name}.weight' if name else 'weight'] = (
                module.weight.detach().cpu().numpy().copy()
            )
    values = {
        name: parameter.detach().cpu().numpy().copy()
        for name, parameter in agent.agent_networks.named_parameters()
        if parameter.requires_grad and id(parameter) not in internal_ids
    }
    values.update(effective_weights)
    return values


def _role(name):
    return 'critic' if name.startswith('critic.') else 'actor'


def _distance(current, reference):
    square, reference_square = 0.0, 0.0
    for name, value in current.items():
        left, right = value.astype(np.float64), reference[name].astype(np.float64)
        square += float(np.square(left - right).sum())
        reference_square += float(np.square(right).sum())
    distance, norm = math.sqrt(square), math.sqrt(reference_square)
    relative = distance / norm if norm else (0.0 if distance == 0 else None)
    return distance, relative, norm == 0.0


class PlasticityRecorder:
    """The caller supplies pre-step task identity and the live PPO buffer index.

    Each launch has its own recording directory. Inputs are the already
    normalized inputs used by the policy. Fixed probes belong to this run/task,
    and are not a shared reference distribution across algorithms.
    """

    def __init__(self, agent, output_dir, run, *, interval=25000, sample_size=1024,
                 dormant_threshold=0.01, saturation_threshold=0.99,
                 rank_rtol=1e-6, rank_atol=0.0):
        if not str(run['env']).lower().startswith('metaworld'):
            raise ValueError('PlasticityRecorder is only supported for MetaWorld')
        if agent.image_network or agent.num_envs != 1:
            raise ValueError('MetaWorld diagnostics require a single-environment MLP')
        if interval <= 0 or sample_size < 2:
            raise ValueError('interval must be positive and sample_size at least two')
        self.agent, self.run = agent, dict(run)
        self.interval, self.sample_size = int(interval), int(sample_size)
        self.options = dict(dormant_threshold=float(dormant_threshold),
                            saturation_threshold=float(saturation_threshold),
                            rank_rtol=float(rank_rtol), rank_atol=float(rank_atol))
        parent = Path(output_dir)
        parent.mkdir(parents=True, exist_ok=True)
        number = 1
        while True:
            self.directory = parent / f'recording_{number:04d}'
            try:
                self.directory.mkdir()
                break
            except FileExistsError:
                number += 1
        self.initial = _parameters(agent)
        self.previous = {name: value.copy() for name, value in self.initial.items()}
        self.task_initial = self.previous
        self.task = None
        self.task_start_step = 0
        self.fixed = None
        self.fixed_steps = np.empty(0, dtype=np.int64)
        self.task_has_record = False
        self.buffer_tasks = np.full(agent.rollout_num_steps, -1, dtype=np.int64)
        self.buffer_steps = np.zeros(agent.rollout_num_steps, dtype=np.int64)
        self.next_due, self.last_record_step = self.interval, None
        self.ppo_update_id, self.last_update_step = 0, 0
        manifest = {
            'schema_version': 1, 'protocol': PROTOCOL, 'run': self.run,
            'interval': self.interval, 'sample_size': self.sample_size, **self.options,
            'schedule': 'first_complete_ppo_update_at_or_after_interval',
            'on_policy_probe': 'evenly_spaced_current_task_inputs_from_latest_buffer',
            'fixed_probe': 'first_sample_size_inputs_from_completed_rollouts_of_this_run_task',
            'feature_location': 'post_hidden_activation',
            'input_space': 'frozen_normalized_policy_input; never_normalized_twice',
            'hessian_recorded': False,
            'nonfinite_json': 'null; inspect rank_deficiency and stored full spectra',
        }
        (self.directory / 'manifest.json').write_text(
            json.dumps(_json_safe(manifest), ensure_ascii=False, indent=2, allow_nan=False),
            encoding='utf-8',
        )

    def before_transition(self, metadata, global_step, env=None):
        """Call before env.step: MetaWorld may switch internally during step."""
        task = {'task_id': int(metadata['task_id']), 'task_name': str(metadata['task_name'])}
        if self.task != task:
            self.task, self.task_start_step = task, int(global_step)
            self.task_initial = _parameters(self.agent)
            self.fixed, self.fixed_steps = None, np.empty(0, dtype=np.int64)
            self.task_has_record = False
        if self.last_record_step is None:
            self._record(int(global_step), ['initialization'], [], env, weights_only=True)
        index = self.agent.step
        self.buffer_tasks[index] = task['task_id']
        self.buffer_steps[index] = int(global_step) + 1

    def _current_inputs(self):
        indices = np.flatnonzero(
            (self.buffer_steps > 0) & (self.buffer_tasks == self.task['task_id'])
        )
        indices = indices[np.argsort(self.buffer_steps[indices])]
        observations = self.agent.obs[indices].reshape(len(indices), -1)
        return observations.detach().cpu().numpy().copy(), self.buffer_steps[indices].copy()

    def after_transition(self, global_step, env=None):
        if self.agent.step != 0:
            return None
        self.ppo_update_id += 1
        self.last_update_step = int(global_step)
        inputs, steps = self._current_inputs()
        if self.fixed is None:
            self.fixed = inputs[:self.sample_size].copy()
            self.fixed_steps = steps[:self.sample_size].copy()
        elif len(self.fixed) < self.sample_size:
            unseen = steps > (self.fixed_steps[-1] if len(self.fixed_steps) else 0)
            count = self.sample_size - len(self.fixed)
            self.fixed = np.concatenate((self.fixed, inputs[unseen][:count]))
            self.fixed_steps = np.concatenate((self.fixed_steps, steps[unseen][:count]))
        scheduled = []
        while global_step >= self.next_due:
            scheduled.append(self.next_due)
            self.next_due += self.interval
        reasons = (['interval'] if scheduled else [])
        if not self.task_has_record:
            reasons.append('first_completed_rollout_in_task')
        if not reasons:
            return None
        path = self._record(int(global_step), reasons, scheduled, env)
        self.task_has_record = True
        return path

    def finish(self, global_step, env=None):
        if self.task is not None and self.last_record_step != int(global_step):
            return self._record(int(global_step), ['run_end'], [], env)
        return None

    def _record(self, global_step, reasons, scheduled, env, weights_only=False):
        arrays, layers = {}, []

        def array_key(value):
            key = f'array_{len(arrays):04d}'
            arrays[key] = np.asarray(value)
            return key

        def entry(name, role, kind, scope, diagnostics, shape=None, **extra):
            item = dict(name=name, role=role, kind=kind, scope=scope,
                        metrics={}, array_keys={}, **extra)
            if shape is not None:
                item['shape'] = list(shape)
            for key, value in diagnostics.items():
                if isinstance(value, np.ndarray):
                    item['array_keys'][key] = array_key(value)
                elif value is None or isinstance(value, (int, float, bool, str, np.generic)):
                    item['metrics'][key] = _json_safe(value)
            layers.append(item)

        state_keys = {
            name: array_key(value.detach().cpu().numpy().copy())
            for name, value in self.agent.agent_networks.state_dict().items()
        }
        current = _parameters(self.agent)
        groups = [('all_parameters', 'global', current)]
        for role in ('actor', 'critic'):
            groups.append((f'{role}_parameters', role,
                           {name: value for name, value in current.items() if _role(name) == role}))
        groups += [(name, _role(name), {name: value}) for name, value in current.items()]
        for name, role, values in groups:
            metrics = {'norm_l2': math.sqrt(sum(float(np.square(value.astype(np.float64)).sum())
                                               for value in values.values()))}
            for label, reference in [('init', self.initial), ('previous', self.previous),
                                     ('task_start', self.task_initial)]:
                absolute, relative, zero = _distance(values, reference)
                metrics[f'change_from_{label}_l2'] = absolute
                metrics[f'change_from_{label}_relative'] = relative
                metrics[f'{label}_reference_zero'] = zero
            entry(name, role, 'parameter_change', 'parameters', metrics)

        rank_options = {key: self.options[key] for key in ('rank_rtol', 'rank_atol')}
        for role, branch in [('actor', self.agent.agent_networks.actor_mean),
                             ('critic', self.agent.agent_networks.critic)]:
            children = list(branch._modules.items())
            linear_count = sum(isinstance(module, nn.Linear) for _, module in children)
            index = 0
            for position, (module_name, module) in enumerate(children):
                if not isinstance(module, nn.Linear):
                    continue
                index += 1
                name = f'{role}.output' if index == linear_count else f'{role}.hidden_{index}'
                weight = module.weight.detach().cpu().numpy().copy()
                diagnostics = matrix_diagnostics(weight, **rank_options)
                entry(name, role, 'weight', 'parameters', diagnostics, weight.shape,
                      module_name=module_name)
                effective, composition = weight.copy(), 'W'
                if position and isinstance(children[position - 1][1], ScaleLayer):
                    scale = children[position - 1][1].scale.detach().cpu().numpy()
                    effective *= scale
                    composition += ' @ input_scale'
                if position + 1 < len(children) and isinstance(children[position + 1][1], DiagLinear):
                    diagonal = children[position + 1][1].weight.detach().cpu().numpy()
                    effective *= diagonal[:, None]
                    composition = 'post_diagonal @ ' + composition
                effective_diagnostics = (diagnostics if composition == 'W' else
                                         matrix_diagnostics(effective, **rank_options))
                entry(name, role, 'effective_weight', 'parameters', effective_diagnostics,
                      effective.shape, module_name=module_name, composition=composition)

        inputs, steps = (np.empty((0, 0)), np.empty(0, dtype=np.int64)) if weights_only else self._current_inputs()
        count = min(len(inputs), self.sample_size)
        selection = np.linspace(0, len(inputs) - 1, count, dtype=np.int64) if count else []
        probes = {}
        if count:
            probes['on_policy'] = (inputs[selection], steps[selection])
        if not weights_only and self.fixed is not None and len(self.fixed) >= self.sample_size:
            probes['fixed_task'] = (self.fixed, self.fixed_steps)
        probe_metadata = {}
        for scope, (observations, observation_steps) in probes.items():
            probe_metadata[scope] = {
                'input_key': array_key(observations), 'step_key': array_key(observation_steps),
                'sample_count': len(observations), 'task_id': self.task['task_id'],
            }
            with _read_only_forward(self.agent):
                for role, branch in [('actor', self.agent.agent_networks.actor_mean),
                                     ('critic', self.agent.agent_networks.critic)]:
                    value = torch.as_tensor(observations, dtype=torch.float32, device=self.agent.device)
                    index = 0
                    # One Tanh instance can occur at four positions. Visit each
                    # Sequential position, not named_modules' deduplicated hooks.
                    for module_name, module in branch._modules.items():
                        value = module(value)
                        if isinstance(module, nn.Linear):
                            index += 1
                        if not isinstance(module, (nn.Tanh, nn.ReLU)):
                            continue
                        features = value.detach().cpu().numpy().copy()
                        activation = 'tanh' if isinstance(module, nn.Tanh) else 'relu'
                        diagnostics = feature_diagnostics(features, activation=activation, **self.options)
                        name = f'{role}.hidden_{index}'
                        for label in ('raw', 'centered'):
                            entry(name, role, f'feature_{label}', scope, diagnostics[label],
                                  features.shape, module_name=module_name)
                        entry(name, role, 'activation', scope, diagnostics['activation'],
                              features.shape, module_name=module_name, activation=activation)

        normalization = {}
        if env is not None:
            for name in ('normalize_obs', 'normalize_avg_coef', 'reset_obs_stats', 'obs_count'):
                if hasattr(env, name):
                    normalization[name] = _json_safe(getattr(env, name))
            for name in ('obs_mean', 'obs_var'):
                value = getattr(env, name, None)
                if value is not None:
                    normalization[name + '_key'] = array_key(value)
        valid = self.buffer_tasks[self.buffer_steps > 0]
        ids, counts = np.unique(valid, return_counts=True)
        optimizer_steps = [float(state['step']) for state in self.agent.optimizer.state.values()
                           if 'step' in state]
        metadata = {
            'schema_version': 1, 'protocol': PROTOCOL, 'run': self.run,
            'global_step': global_step, **self.task,
            'task_start_step': self.task_start_step,
            'task_step': global_step - self.task_start_step,
            'reason': reasons, 'scheduled_steps': scheduled,
            'ppo_update_id': self.ppo_update_id, 'last_ppo_update_step': self.last_update_step,
            'optimizer_step_count': max(optimizer_steps, default=0),
            'phase': 'after_ppo_update' if global_step == self.last_update_step and global_step else
                     ('initialization' if weights_only else 'between_ppo_updates'),
            'sample_count': count, 'sample_size_limit': self.sample_size,
            'fixed_probe_ready': 'fixed_task' in probes,
            'buffer_task_counts': {str(task_id): int(number) for task_id, number in zip(ids, counts)},
            'environment_task_id_after_step': getattr(env, 'task_counter', None),
            'probe_metadata': probe_metadata, 'normalization': normalization,
            'model_state_keys': state_keys, 'layers': layers,
        }
        target = self.directory / f'step_{global_step:012d}.npz'
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.directory, suffix='.tmp', delete=False) as stream:
                temporary = Path(stream.name)
                np.savez_compressed(stream, metadata_json=np.asarray(json.dumps(
                    _json_safe(metadata), ensure_ascii=False, allow_nan=False)), **arrays)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
        self.previous = current
        self.last_record_step = global_step
        return target
