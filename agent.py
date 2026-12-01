#####
# PPO/RPO implementation from CleanRL  (https://docs.cleanrl.dev/rl-algorithms/ppo/#ppopy)
# 
#####


import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.normal import Normal
from torch.distributions.categorical import Categorical

from collections import OrderedDict

from utils import GroupSort
from utils import (create_block_diag_matrix, IdentityActivation,
                                    DiagLinear, ScaleLayer, ConcatReLU)
from regularizers import SpectralRegularizer, isometry_penalty, InitSpectrumRegularizer
from interventions import ContinualBackprop, ReDo
from pion_optimizer import build_pion_optimizer, pion_named_weights, PION_UPDATE_MODES, PION_GRAD_PREPROCESS, PION_NORM_MODES, PION_SPECTRUM_MODES
from bcd_pion import BCDLinear, BCDPion, build_bcd_pion_optimizer, convert_hidden_to_bcd
from pion_initialization import initialize_pion_weights, validate_pion_initialization
from pion_init_options import canonicalize_pion_initialization
from cayley_optimizer import install_cayley, cayley_parameter_groups
from adam_rms_optimizer import build_adam_rms_optimizer
from hyperball_optimizer import build_hyperball_optimizer


def _validate_parseval_groups(network_type, parseval_num_groups):
    """Reject grouped Parseval on heterogeneous-width image networks."""
    groups = int(parseval_num_groups)
    if groups < 1:
        raise ValueError('parseval_num_groups must be at least 1')
    if str(network_type).lower() in ('impala', 'atari') and groups > 1:
        raise ValueError(
            'parseval_num_groups > 1 is only supported by fixed-width MLPs; '
            f"the {network_type} CNN has heterogeneous layer widths"
        )


# torch.manual_seed(5)
# import random
# random.seed(5)
# np.random.seed(5)


class PPO_Agent:
    def __init__(self, env, device, learning_rate=0.0003, num_envs=1, rollout_num_steps=128, 
                 gamma=0.99, gae_lambda=0.95, num_minibatches=4, update_epochs=4, minibatch_size=32,
                 norm_adv=True, clip_coef=0.2, clip_vloss=True, ent_coef=0.0,
                 vf_coef=0.5, max_grad_norm=0.5, target_kl=None,
                 layer_norm=False, layer_norm_no_params=False,
                 weight_decay=0, tuned_adam=False, adam_rms=False, adam_rms_constant=0.2,
                 hyperball=False,
                 pion=False, pion_rms_constant=0.2, pion_exponential='taylor2',
                 pion_init='benchmark', pion_init_gain=None, pion_init_std=0.02, pion_mode='bilateral',
                 pion_grad_preprocess='none', pion_norm_mode='absolute', pion_rho=1.0,
                 pion_spectrum_mode='fixed', pion_sigma_min=0.0, pion_sigma_max=1.0,
                 pion_spectral_clip_alpha=0.0, pion_spectral_clip_every=50000,
                 pion_head_lr=None, pion_clip_lr=None,
                 bcd_pion=False, bcd_mode='alternate', bcd_couple=True,
                 bcd_sigma_min=0.1, bcd_sigma_max=4.0,
                 bcd_spectrum_lr=None, bcd_spectrum_every=5,
                 bcd_rho_max=0.7, bcd_couple_lr=None, bcd_couple_every=5,
                 network_type='mlp',
                 weight_init='orthogonal', add_diag_layer=False,
                 parseval_reg=0, parseval_norm=False, parseval_last_layer=False, parseval_num_groups=1,
                 iso_reg=0,
                 spectral_reg=0, spectral_reg_k=2, spectral_reg_power_iterations=1,
                 init_spectrum_reg=0,
                 cbp_replacement_rate=0.0, cbp_maturity_threshold=1000, cbp_decay_rate=0.99,
                 redo_threshold=None, redo_period=1, intervention_samples=512,
                 perturb=0.0, perturb_dist='xavier',
                 regen=0.0, regen_wasserstein=False,
                 rpo_alpha=0, net_width=64, net_activation='tanh', init_gain=None,
                 input_scale=1, learnable_input_scale=False,
                 seed=None, cayley=False, cayley_learning_rate=None, cayley_init='benchmark',
                 cayley_init_gain=None, cayley_init_std=0.02, *args, **kwargs):

        self.env = env
        self.device = device
        self.learning_rate = learning_rate
        self.num_envs = num_envs
        self.rollout_num_steps = rollout_num_steps
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.num_minibatches = num_minibatches
        self.update_epochs = update_epochs
        self.norm_adv = norm_adv
        # C-CHAIN normalizes the complete Procgen rollout once. FAME and the
        # existing MLP PPO normalize each optimizer minibatch instead.
        self.advantage_normalization_scope = (
            'disabled' if not norm_adv else
            ('rollout' if str(network_type).lower() == 'impala' else 'minibatch')
        )
        self.clip_coef = clip_coef
        self.clip_vloss = clip_vloss
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.target_kl = target_kl
        self.seed = seed

        self.layer_norm = layer_norm
        self.layer_norm_no_params = layer_norm_no_params
        self.weight_decay = weight_decay
        self.tuned_adam = tuned_adam
        self.adam_rms = bool(adam_rms)
        self.adam_rms_constant = float(adam_rms_constant)
        self.hyperball = bool(hyperball)
        self.pion = bool(pion)
        self.cayley = bool(cayley)
        self.cayley_controller = None
        if self.cayley and self.pion:
            raise ValueError('Cayley and Pion are separate methods')
        if self.adam_rms and (self.pion or self.cayley or tuned_adam):
            raise ValueError('Adam update RMS is a standalone optimizer; incompatible with pion, cayley or tuned_adam')
        if self.adam_rms and weight_decay:
            raise ValueError('Adam update RMS does not support weight_decay')
        if self.adam_rms and not 0 < self.adam_rms_constant < float('inf'):
            raise ValueError('adam_rms_constant must be finite and positive')
        if self.hyperball and (self.pion or self.cayley or tuned_adam or self.adam_rms):
            raise ValueError('Hyperball is a standalone optimizer; incompatible with pion, cayley, tuned_adam or adam_rms')
        if self.hyperball and weight_decay:
            raise ValueError('Hyperball does not support weight_decay')
        if cayley_learning_rate is not None and not self.cayley:
            raise ValueError('cayley_learning_rate requires cayley=True')
        if self.cayley:
            self.cayley_learning_rate = float(
                self.learning_rate if cayley_learning_rate is None else cayley_learning_rate
            )
            if not 0 < self.cayley_learning_rate < float('inf'):
                raise ValueError('cayley_learning_rate must be finite and positive')
            self.cayley_init = canonicalize_pion_initialization(cayley_init)
            self.cayley_init_gain = cayley_init_gain
            self.cayley_init_std = float(cayley_init_std)
            validate_pion_initialization(
                self.cayley_init, gain=self.cayley_init_gain,
                std=self.cayley_init_std, init_gain=init_gain,
            )
        self.pion_rms_constant = float(pion_rms_constant)
        self.pion_exponential = str(pion_exponential)
        self.pion_init = str(pion_init)
        self.pion_init_gain = None if pion_init_gain is None else float(pion_init_gain)
        self.pion_init_std = float(pion_init_std)
        self.pion_mode = str(pion_mode)
        self.pion_grad_preprocess = str(pion_grad_preprocess)
        self.pion_norm_mode = str(pion_norm_mode)
        self.pion_rho = float(pion_rho)
        self.pion_spectrum_mode = str(pion_spectrum_mode)
        self.pion_sigma_min = float(pion_sigma_min)
        self.pion_sigma_max = float(pion_sigma_max)
        self.pion_spectral_clip_alpha = float(pion_spectral_clip_alpha)
        self.pion_spectral_clip_every = int(pion_spectral_clip_every)
        self.pion_head_lr = None if pion_head_lr is None else float(pion_head_lr)
        self.pion_clip_lr = None if pion_clip_lr is None else float(pion_clip_lr)
        self.pion_initialization = None
        self.bcd_pion = bool(bcd_pion)
        self.bcd_mode = str(bcd_mode)
        self.bcd_couple = bool(bcd_couple)
        self.bcd_sigma_min = float(bcd_sigma_min)
        self.bcd_sigma_max = float(bcd_sigma_max)
        self.bcd_spectrum_lr = None if bcd_spectrum_lr is None else float(bcd_spectrum_lr)
        self.bcd_spectrum_every = int(bcd_spectrum_every)
        self.bcd_rho_max = float(bcd_rho_max)
        self.bcd_couple_lr = None if bcd_couple_lr is None else float(bcd_couple_lr)
        self.bcd_couple_every = int(bcd_couple_every)
        if self.bcd_pion:
            if self.pion or self.cayley or self.tuned_adam or self.adam_rms or self.hyperball:
                raise ValueError('BCD-Pion is a standalone optimizer; incompatible with pion/cayley/tuned_adam/adam_rms/hyperball')
            if self.bcd_mode not in ('bilateral', 'alternate', 'left_only', 'right_only'):
                raise ValueError('bcd_mode must be bilateral/alternate/left_only/right_only')
            if not 0 <= self.bcd_sigma_min < self.bcd_sigma_max:
                raise ValueError('bcd requires 0 <= sigma_min < sigma_max')
            if not 0 < self.bcd_rho_max < 1:
                raise ValueError('bcd requires 0 < rho_max < 1')
        if self.pion:
            self.pion_init = canonicalize_pion_initialization(self.pion_init)
            if not 0 < self.pion_rms_constant < float('inf'):
                raise ValueError('pion_rms_constant must be finite and positive')
            if self.pion_exponential not in ('taylor2', 'taylor4', 'exact', 'cayley', 'polar_express'):
                raise ValueError('pion_exponential must be taylor2, taylor4, exact, cayley or polar_express')
            if self.pion_mode not in PION_UPDATE_MODES:
                raise ValueError('pion_mode must be one of ' + ', '.join(PION_UPDATE_MODES))
            if self.pion_grad_preprocess not in PION_GRAD_PREPROCESS:
                raise ValueError('pion_grad_preprocess must be one of ' + ', '.join(PION_GRAD_PREPROCESS))
            if self.pion_norm_mode not in PION_NORM_MODES:
                raise ValueError('pion_norm_mode must be one of ' + ', '.join(PION_NORM_MODES))
            if self.pion_norm_mode == 'relative' and not 0 < self.pion_rho < float('inf'):
                raise ValueError('pion_rho must be finite and positive for relative norm')
            if self.pion_spectrum_mode not in PION_SPECTRUM_MODES:
                raise ValueError('pion_spectrum_mode must be one of ' + ', '.join(PION_SPECTRUM_MODES))
            if self.pion_spectrum_mode != 'fixed' and self.pion_spectral_clip_alpha > 0:
                raise ValueError('pion_spectrum_mode and pion_spectral_clip_alpha are mutually exclusive')
            if self.pion_spectrum_mode == 'learnable' and not (0 <= self.pion_sigma_min < self.pion_sigma_max < float('inf')):
                raise ValueError('pion learnable spectrum requires 0 <= pion_sigma_min < pion_sigma_max')
            validate_pion_initialization(
                self.pion_init, gain=self.pion_init_gain,
                std=self.pion_init_std, init_gain=init_gain,
            )
            if self.pion_head_lr is not None and not 0 < self.pion_head_lr < float('inf'):
                raise ValueError('pion_head_lr must be finite and positive')
            if self.pion_clip_lr is not None and not 0 < self.pion_clip_lr < float('inf'):
                raise ValueError('pion_clip_lr must be finite and positive')
        if self.pion or self.cayley or self.bcd_pion:
            # Pion 的 adamw 梯度预处理需要 weight_decay（解耦权重衰减）；其余 pion/cayley/bcd 仍拒绝。
            weight_decay_conflict = weight_decay
            if self.pion and self.pion_grad_preprocess == 'adamw':
                weight_decay_conflict = 0.0
            conflicts = {
                'weight_decay': weight_decay_conflict, 'parseval_reg': parseval_reg,
                'iso_reg': iso_reg, 'spectral_reg': spectral_reg,
                'cbp_replacement_rate': cbp_replacement_rate,
                'redo_threshold': redo_threshold is not None,
                'perturb': perturb, 'regen': regen,
                'regen_wasserstein': regen_wasserstein,
                'add_diag_layer': add_diag_layer,
                'learnable_input_scale': learnable_input_scale,
                'layer_norm': layer_norm,
                'layer_norm_no_params': layer_norm_no_params,
                'parseval_norm': parseval_norm,
                'parseval_last_layer': parseval_last_layer,
            }
            enabled = [name for name, value in conflicts.items() if value]
            if enabled:
                method = 'Cayley' if self.cayley else ('BCD-Pion' if self.bcd_pion else 'Pion')
                raise ValueError(method + ' is a standalone method; incompatible options: '
                                 + ', '.join(enabled))
        self.parseval_reg = parseval_reg
        self.parseval_norm = parseval_norm
        if parseval_last_layer:
            raise ValueError(
                'parseval_last_layer=True is unsupported: Parseval regularization '
                'applies to hidden layers only'
            )
        self.parseval_last_layer = False
        self.parseval_num_groups = parseval_num_groups
        self.iso_reg = iso_reg
        self.spectral_reg = spectral_reg
        self.spectral_reg_k = spectral_reg_k
        self.spectral_reg_power_iterations = spectral_reg_power_iterations
        self.init_spectrum_reg = init_spectrum_reg
        if float(rpo_alpha) != 0.0:
            raise ValueError(
                'rpo_alpha must be 0: this project is configured for PPO-only experiments'
            )
        self.rpo_alpha = 0.0

        cbp_replacement_rate = 0.0 if cbp_replacement_rate is None else cbp_replacement_rate
        self.perturb = perturb  # for shrink-and-perturb. Shrink is implemented through weight decay
        self.perturb_dist = perturb_dist  # either "xavier" or "orthogonal". The type of noise to add.
        self.cbp_replacement_rate = float(cbp_replacement_rate)
        self.cbp_maturity_threshold = int(cbp_maturity_threshold)
        self.cbp_decay_rate = float(cbp_decay_rate)
        self.redo_threshold = redo_threshold
        self.redo_period = int(redo_period)
        self.intervention_samples = int(intervention_samples)
        self.cbp_recycled = 0
        self.redo_recycled = 0
        self.redo_dormant_ratio = 0.0
        self.redo_checks = 0
        self.regen = regen  # renegerative regularizer coefficient. l2-reg towards the initial parameters
        self.regen_wasserstein = regen_wasserstein

        self.network_type = network_type
        self.add_diag_layer = add_diag_layer
        self.weight_init = weight_init
        self.net_width = net_width
        self.net_activation = net_activation
        self.init_gain = init_gain  # gain value for orthogonal init
        self.input_scale = input_scale
        self.learnable_input_scale = learnable_input_scale

        self.discrete_action_space = isinstance(self.env.env.action_space, gym.spaces.Discrete)  # check to dynamically make network for continuous or discrete action spaces

        if seed is not None:
            torch.manual_seed(seed)

        if minibatch_size is not None:
            self.minibatch_size = minibatch_size
            self.rollout_num_steps = self.minibatch_size * self.num_minibatches
            # if minibatch size is specified, we override the rollout_num_steps with appropriate value
            self.batch_size = int(self.num_envs * self.rollout_num_steps)
        else:
            self.batch_size = int(self.num_envs * self.rollout_num_steps)
            self.minibatch_size = int(self.batch_size // self.num_minibatches)

        self.update_counter = 0
        self.step = 0

        self.mode = 'train'
        self.image_obs = len(self.env.env.observation_space.shape) > 1
        self.image_network = (
            self.image_obs
            and self.network_type.lower() in ('impala', 'atari')
        )
        _validate_parseval_groups(self.network_type, self.parseval_num_groups)

        self.agent_networks = AgentNetworks(env.env, network_type, layer_norm=self.layer_norm, layer_norm_no_params=self.layer_norm_no_params,
                                            rpo_alpha=self.rpo_alpha, weight_init=self.weight_init, init_gain=self.init_gain,
                                            net_width=self.net_width, activation=self.net_activation,
                                            parseval_reg=self.parseval_reg, add_diag_layer=self.add_diag_layer,
                                            input_scale=input_scale, learnable_input_scale=learnable_input_scale,
                                            discrete_action_space=self.discrete_action_space).to(self.device)
        if self.bcd_pion:
            convert_hidden_to_bcd(self.agent_networks, couple=self.bcd_couple)
        if self.pion:
            named_weights = pion_named_weights(self.agent_networks)
            self.pion_initialization = initialize_pion_weights(
                named_weights, mode=self.pion_init, gain=self.pion_init_gain,
                std=self.pion_init_std, init_gain=self.init_gain,
                weight_init=self.weight_init, image_network=self.image_network,
            )
        if self.cayley:
            self.cayley_initialization = initialize_pion_weights(
                pion_named_weights(self.agent_networks), mode=self.cayley_init,
                gain=self.cayley_init_gain, std=self.cayley_init_std,
                init_gain=self.init_gain, weight_init=self.weight_init,
                image_network=self.image_network,
            )
            self.cayley_initialization['protocol'] = 'cayley_hidden_initialization_v1'
            self.cayley_initialization['weight_init_field'] = 'benchmark_network_initialization_before_cayley_override'
            if self.cayley_initialization['gain_source'] == 'pion_init_gain':
                self.cayley_initialization['gain_source'] = 'cayley_init_gain'
            self.cayley_controller = install_cayley(self.agent_networks)
        # Image benchmarks use one shared encoder with separate policy/value
        # heads. Regularize each shared model once rather than double-counting
        # its encoder through the two heads.
        self.regularization_networks = self.agent_networks.regularization_networks()
        self.spectral_regularizer = None
        if self.spectral_reg > 0:
            self.spectral_regularizer = SpectralRegularizer(
                self.regularization_networks,
                exponent=self.spectral_reg_k,
                power_iterations=self.spectral_reg_power_iterations,
            )
        self.init_spectrum_regularizer = None
        if self.init_spectrum_reg > 0:
            self.init_spectrum_regularizer = InitSpectrumRegularizer(
                self.regularization_networks,
            )
        if self.regen > 0:  # make a copy of the initial weights (we don't update these)
            self.agent_networks_init = AgentNetworks(env.env, network_type, layer_norm=self.layer_norm, layer_norm_no_params=self.layer_norm_no_params,
                                            rpo_alpha=self.rpo_alpha, weight_init=self.weight_init, init_gain=self.init_gain,
                                            net_width=self.net_width, activation=self.net_activation, add_diag_layer=self.add_diag_layer,
                                            parseval_reg=self.parseval_reg, input_scale=input_scale, learnable_input_scale=learnable_input_scale,
                                            discrete_action_space=self.discrete_action_space).to(self.device)
            self.agent_networks_init.load_state_dict(self.agent_networks.state_dict())
            self.agent_networks_init.requires_grad_(False)

        # Cayley changes the trainable coordinates, not the benchmark optimizer.
        optimizer_parameters = (
            cayley_parameter_groups(self.agent_networks, lr=self.learning_rate,
                                    cayley_lr=self.cayley_learning_rate)
            if self.cayley else self.agent_networks.parameters()
        )
        if self.bcd_pion:
            self.optimizer = build_bcd_pion_optimizer(
                self.agent_networks, lr=self.learning_rate,
                rms_constant=self.pion_rms_constant,
                mode=self.bcd_mode,
                sigma_min=self.bcd_sigma_min, sigma_max=self.bcd_sigma_max,
                spectrum_lr=self.bcd_spectrum_lr, spectrum_every=self.bcd_spectrum_every,
                rho_max=self.bcd_rho_max, couple_lr=self.bcd_couple_lr, couple_every=self.bcd_couple_every,
                adam_eps=1e-3 if self.tuned_adam else 1e-5,
                betas=(0.9, 0.9) if self.tuned_adam else (0.9, 0.999),
            )
        elif self.pion:
            self.optimizer = build_pion_optimizer(
                self.agent_networks, lr=self.learning_rate,
                head_lr=self.pion_head_lr,
                spectral_clip_lr=self.pion_clip_lr,
                rms_constant=self.pion_rms_constant,
                exponential=self.pion_exponential,
                adam_eps=1e-3 if self.tuned_adam else 1e-5,
                betas=(0.9, 0.9) if self.tuned_adam else (0.9, 0.999),
                mode=self.pion_mode,
                grad_preprocess=self.pion_grad_preprocess,
                weight_decay=self.weight_decay,
                norm_mode=self.pion_norm_mode,
                rho=self.pion_rho,
                spectral_clip_alpha=self.pion_spectral_clip_alpha,
                spectral_clip_every=self.pion_spectral_clip_every,
                spectrum_mode=self.pion_spectrum_mode,
                sigma_min=self.pion_sigma_min,
                sigma_max=self.pion_sigma_max,
            )
        elif self.adam_rms:
            self.optimizer = build_adam_rms_optimizer(
                self.agent_networks, lr=self.learning_rate,
                rms_constant=self.adam_rms_constant,
                betas=(0.9, 0.999), adam_eps=1e-5,
            )
        elif self.hyperball:
            self.optimizer = build_hyperball_optimizer(
                self.agent_networks, lr=self.learning_rate,
                betas=(0.9, 0.999), adam_eps=1e-5,
            )
        elif self.tuned_adam:
            if weight_decay > 0:
                self.optimizer = optim.AdamW(optimizer_parameters, lr=self.learning_rate,
                                             betas=(0.9, 0.9), eps=1e-3, weight_decay=weight_decay)
            else:
                self.optimizer = optim.Adam(optimizer_parameters, lr=self.learning_rate,
                                            betas=(0.9, 0.9), eps=1e-3)
        else:
            if weight_decay > 0:
                self.optimizer = optim.AdamW(optimizer_parameters, lr=self.learning_rate,
                                             eps=1e-5, weight_decay=weight_decay)
            else:
                self.optimizer = optim.Adam(optimizer_parameters, lr=self.learning_rate, eps=1e-5)

        intervention_networks = self.agent_networks.intervention_networks()
        self.cbp_handlers = []
        if self.cbp_replacement_rate > 0.0:
            self.cbp_handlers = [
                ContinualBackprop(
                    network,
                    replacement_rate=self.cbp_replacement_rate,
                    maturity_threshold=self.cbp_maturity_threshold,
                    decay_rate=self.cbp_decay_rate,
                    n_analysis_samples=self.intervention_samples,
                )
                for network in intervention_networks
            ]

        # Official RL GnT observes only the current optimizer minibatch.
        for handler in self.cbp_handlers:
            handler.set_capture_enabled(False)

        self.redo_handlers = []
        if self.redo_threshold is not None:
            self.redo_handlers = [
                ReDo(
                    network,
                    period=self.redo_period,
                    threshold=float(self.redo_threshold),
                    n_analysis_samples=self.intervention_samples,
                )
                for network in intervention_networks
            ]

        # ReDo measures a fresh batch under current weights only when due.
        # Do not mix rollout/evaluation/old-minibatch activations in its score.
        for handler in self.redo_handlers:
            handler.set_capture_enabled(False)

        if self.image_network:
            observation_buffer_shape = (
                self.rollout_num_steps,
                self.num_envs,
                *env.env.observation_space.shape,
            )
        else:
            observation_buffer_shape = (
                self.rollout_num_steps,
                self.num_envs,
                np.array(env.env.observation_space.shape).prod(),
            )
        self.obs = torch.zeros(observation_buffer_shape, device=device)
        self.actions = torch.zeros((self.rollout_num_steps, self.num_envs) + self.env.env.action_space.shape).to(device)
        self.logprobs = torch.zeros((self.rollout_num_steps, self.num_envs)).to(device)
        self.rewards = torch.zeros((self.rollout_num_steps, self.num_envs)).to(device)
        self.dones = torch.zeros((self.rollout_num_steps, self.num_envs)).to(device)
        self.values = torch.zeros((self.rollout_num_steps, self.num_envs)).to(device)
        self.task_boundaries = torch.zeros_like(self.dones, dtype=torch.bool)
        self.task_boundary_values = torch.zeros_like(self.values)

        # for logs
        self.explained_var = None
        self.entropy = None

        # print("PARAMETERS")
        # for name, param in self.agent_networks.actor_mean.named_parameters():
        #     print(name, param.shape)

    def _format_observation(self, obs):
        obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        if self.image_network:
            expected_ndim = len(self.env.env.observation_space.shape)
            if obs.ndim == expected_ndim:
                obs = obs.unsqueeze(0)
        elif self.image_obs:
            obs = obs.flatten()
        return obs

    def act(self, obs):
        obs = self._format_observation(obs)
        if self.mode == 'train':
            with torch.no_grad():
                action, logprob, _, value = self.agent_networks.get_action_and_value(obs)
                # this stores the relevant quantities to the update after
                self.values[self.step] = value.flatten()
                self.actions[self.step] = action
                self.logprobs[self.step] = logprob

        elif self.mode == 'eval':
            with torch.no_grad():
                action, logprob, _, value = self.agent_networks.get_action_and_value(obs)

        return action.cpu().numpy()

    def update(self, obs, next_obs, action, reward, terminated, truncated, info):
        ## update saved transition info'
        self.rewards[self.step] = torch.tensor(reward).to(self.device).view(-1)
        obs = self._format_observation(obs)
        next_obs = self._format_observation(next_obs)
        next_done_array = np.logical_or(
            np.asarray(terminated), np.asarray(truncated)
        ).reshape(-1)
        if next_done_array.size == 1 and self.num_envs > 1:
            next_done_array = np.repeat(next_done_array, self.num_envs)
        if next_done_array.size != self.num_envs:
            raise ValueError(
                f'Expected {self.num_envs} done flags, got '
                f'{next_done_array.size}'
            )
        next_done = torch.as_tensor(
            next_done_array, dtype=torch.float32, device=self.device
        )
        # edited done from original CleanRL code. self.dones[t] here corresponds to dones[t+1] in original code

        self.obs[self.step] = obs  # todo check
        self.dones[self.step] = next_done  # terminated
        task_boundary = isinstance(info, dict) and bool(info.get('task_boundary', False))
        self.task_boundaries[self.step] = task_boundary
        self.task_boundary_values[self.step].zero_()
        if task_boundary and not bool(torch.all(next_done.bool())):
            # Capture the old task's value before main resets to the next task.
            # A rollout may span a Procgen task switch, so values[t + 1] may
            # instead belong to the new task when GAE is eventually computed.
            with torch.no_grad():
                boundary_values = self.agent_networks.get_value(next_obs).reshape(-1)
                self.task_boundary_values[self.step] = torch.where(
                    next_done.bool(), torch.zeros_like(boundary_values), boundary_values
                )

        self.step += 1
        self.step = self.step % self.rollout_num_steps

        # do an update if enough transitions have been collected
        if self.step == 0:
            self._update_parameters(next_obs, next_done)
            # print('updating parameters')
        self.update_counter += 1

    def _compute_gae(self, next_obs, next_done):
        """Bootstrap within each task, without carrying GAE across task resets."""
        with torch.no_grad():
            next_value = self.agent_networks.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(self.rewards).to(self.device)
            lastgaelam = 0
            for t in reversed(range(self.rollout_num_steps)):
                if t == self.rollout_num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - self.dones[t]
                    nextvalues = self.values[t + 1]
                nextvalues = torch.where(
                    self.task_boundaries[t], self.task_boundary_values[t], nextvalues
                )
                delta = self.rewards[t] + self.gamma * nextvalues * nextnonterminal - self.values[t]
                trace_continues = nextnonterminal * (~self.task_boundaries[t]).float()
                advantages[t] = lastgaelam = delta + self.gamma * self.gae_lambda * trace_continues * lastgaelam
            returns = advantages + self.values
        return advantages, returns

    def _update_parameters(self, next_obs, next_done):
        advantages, returns = self._compute_gae(next_obs, next_done)

        ## optimize policy and value network
        if self.image_network:
            b_obs = self.obs.reshape((-1, *self.env.env.observation_space.shape))
        else:
            b_obs = self.obs.reshape((-1, np.array(self.env.env.observation_space.shape).prod()))
        b_logprobs = self.logprobs.reshape(-1)
        b_actions = self.actions.reshape((-1,) + self.env.env.action_space.shape)
        b_advantages = advantages.reshape(-1)
        if self.advantage_normalization_scope == 'rollout':
            b_advantages = (
                (b_advantages - b_advantages.mean())
                / (b_advantages.std() + 1e-8)
            )
        b_returns = returns.reshape(-1)
        b_values = self.values.reshape(-1)

        b_inds = np.arange(self.batch_size)
        clipfracs = []
        for epoch in range(self.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, self.batch_size, self.minibatch_size):
                end = start + self.minibatch_size
                mb_inds = b_inds[start:end]

                if self.cayley_controller is not None:
                    self.cayley_controller.begin_minibatch()
                for handler in self.cbp_handlers:
                    handler.begin_minibatch()
                try:
                    if self.discrete_action_space:
                        _, newlogprob, entropy, newvalue = self.agent_networks.get_action_and_value(
                            b_obs[mb_inds], b_actions.long()[mb_inds]
                        )
                    else:
                        _, newlogprob, entropy, newvalue = self.agent_networks.get_action_and_value(
                            b_obs[mb_inds], b_actions[mb_inds]
                        )
                finally:
                    for handler in self.cbp_handlers:
                        handler.end_minibatch()

                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    # calculate approx_kl http://joschu.net/blog/kl-approx.html
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs += [((ratio - 1.0).abs() > self.clip_coef).float().mean().item()]

                mb_advantages = b_advantages[mb_inds]
                if self.advantage_normalization_scope == 'minibatch':
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - self.clip_coef, 1 + self.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                newvalue = newvalue.view(-1)
                if self.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds],
                        -self.clip_coef,
                        self.clip_coef,
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                    v_loss = 0.5 * v_loss_max.mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - self.ent_coef * entropy_loss + v_loss * self.vf_coef

                ##### Parseval reg
                if self.parseval_reg > 0:
                    def parseval_reg_network(named_parameters):
                        loss_reg = 0

                        for name, param in named_parameters:
                            if 'weight' in name and 'orthog' in name and param.requires_grad:
                                # print(self.init_gain)
                                if self.init_gain is None:
                                    scale = 2 # sqrt(2)**2
                                else:
                                    scale = self.init_gain **2

                                temp_par = param.reshape(param.shape[0], -1)
                                if self.parseval_norm:
                                    temp_par = temp_par / torch.norm(
                                        temp_par, dim=1, keepdim=True
                                    ).clamp_min(1e-12)

                                # weight matrices right multiply by their inputs
                                if self.parseval_num_groups == 1:
                                    loss_reg = loss_reg + torch.norm(
                                        torch.matmul(temp_par, temp_par.t()) - scale * torch.eye(
                                            temp_par.shape[0], device=temp_par.device, dtype=temp_par.dtype
                                        ),
                                        p='fro') ** 2
                                elif self.parseval_num_groups > 1:
                                    if self.net_width % self.parseval_num_groups != 0:
                                        raise AssertionError(
                                            f'net_width ({self.net_width}) has to be divisible by parseval_num_groups ({self.parseval_num_groups})')

                                    neuron_group_size = self.net_width // self.parseval_num_groups
                                    mask_matrix = create_block_diag_matrix(
                                        neuron_group_size, self.parseval_num_groups
                                    ).to(device=temp_par.device, dtype=temp_par.dtype)

                                    loss_reg = loss_reg + torch.norm(
                                        mask_matrix * torch.matmul(temp_par, temp_par.t()) - scale * torch.eye(
                                            temp_par.shape[0], device=temp_par.device, dtype=temp_par.dtype
                                        ),
                                        p='fro') ** 2
                        return loss_reg

                    parseval_penalty = sum(
                        parseval_reg_network(network.named_parameters())
                        for network in self.regularization_networks
                    )
                    loss = (
                        loss
                        + self.parseval_reg
                        * (64 / self.net_width) ** 2
                        * parseval_penalty
                    )

                    #  (self.net_width / 64) This factor is used since the original parseval_reg was tuned for width 64
                #####

                if self.iso_reg > 0:
                    loss = loss + self.iso_reg * isometry_penalty(
                        self.regularization_networks
                    )

                if self.spectral_regularizer is not None:
                    loss = loss + self.spectral_reg * self.spectral_regularizer()

                if self.init_spectrum_regularizer is not None:
                    loss = loss + self.init_spectrum_reg * self.init_spectrum_regularizer()

                if self.regen > 0:  # add regenerative regularization
                    loss_regen = 0
                    # two versions: standard or wasserstein (sorted parameters)
                    if not self.regen_wasserstein:
                        # standard
                        initial_networks = (
                            self.agent_networks_init.regularization_networks()
                        )
                        for network, initial_network in zip(
                            self.regularization_networks, initial_networks
                        ):
                            for param, param_init in zip(
                                network.parameters(), initial_network.parameters()
                            ):
                                loss_regen = (
                                    loss_regen
                                    + torch.linalg.vector_norm(param - param_init) ** 2
                                    / param.numel()
                                )

                    else:
                        # wasserstein version: for each layer, sort params after flattening
                        # a little unclear how to do this with layer norm or the bias units
                        # well, I'm doing it the straightforward way and just applying it directly
                        def compute_regen_wasserstein(parameters, parameters_init):
                            loss_regen_wass = 0
                            for param, param_init in zip(parameters, parameters_init):
                                sorted_param, _ = param.view(-1).sort()
                                sorted_param_init, _ = param_init.view(-1).sort()
                                loss_regen_wass = loss_regen_wass + torch.linalg.vector_norm(
                                    sorted_param - sorted_param_init) ** 2 / param.numel()

                            return loss_regen_wass

                        initial_networks = (
                            self.agent_networks_init.regularization_networks()
                        )
                        for network, initial_network in zip(
                            self.regularization_networks, initial_networks
                        ):
                            loss_regen = loss_regen + compute_regen_wasserstein(
                                network.parameters(), initial_network.parameters()
                            )
                    loss = loss + self.regen * loss_regen


                #####

                self.optimizer.zero_grad()
                loss.backward()
                gradient_norm = nn.utils.clip_grad_norm_(self.agent_networks.parameters(), self.max_grad_norm)
                if self.cayley_controller is not None:
                    # Diagnostics only: use the same scalar applied by the
                    # unchanged benchmark clipping of trainable parameters.
                    self._cayley_log_grad_scale = torch.clamp(
                        self.max_grad_norm / (gradient_norm.detach() + 1e-6), max=1.0
                    )
                self.optimizer.step()

                ### Add noise for shrink-and-perturb
                if self.perturb > 0:
                    dummy_model = AgentNetworks(
                        self.env.env,
                        network_type=self.network_type,
                        layer_norm=self.layer_norm,
                        layer_norm_no_params=self.layer_norm_no_params,
                        weight_init=self.perturb_dist,
                        init_gain=self.init_gain,
                        net_width=self.net_width,
                        activation=self.net_activation,
                        add_diag_layer=self.add_diag_layer,
                        input_scale=self.input_scale,
                        discrete_action_space=self.discrete_action_space,
                    ).to(self.device)

                    # Live Procgen heads always use C-CHAIN's orthogonal
                    # initialization.  The SNP reference model must instead
                    # honor perturb_dist while retaining the policy/value head
                    # scales used by the original implementation.
                    if self.network_type.lower() == 'impala':
                        for output_layer, gain in (
                            (dummy_model.actor_mean.linear_output, 0.01),
                            (dummy_model.critic.linear_output, 1.0),
                        ):
                            if self.perturb_dist == 'xavier':
                                nn.init.xavier_uniform_(
                                    output_layer.weight, gain=gain
                                )
                            elif self.perturb_dist == 'orthogonal':
                                nn.init.orthogonal_(
                                    output_layer.weight, gain=gain
                                )
                    elif (
                        self.network_type.lower() == 'atari'
                        and self.perturb_dist == 'xavier'
                    ):
                        # Match the reference SNP policy-noise scale without
                        # changing Atari's live Xavier initialization. Its
                        # value head and encoder already use unit Xavier gain.
                        nn.init.xavier_uniform_(
                            dummy_model.actor_mean.linear_output.weight, gain=0.01
                        )

                    # The original MLP perturbs multiplicative weights. Apply the
                    # same rule to both Linear and Conv2d weights for IMPALA.
                    dummy_networks = dummy_model.regularization_networks()
                    for network, dummy_network in zip(
                        self.regularization_networks, dummy_networks
                    ):
                        for (name, param), (_, dummy_param) in zip(
                            network.named_parameters(),
                            dummy_network.named_parameters(),
                        ):
                            if (
                                'weight' in name
                                and ('linear' in name or 'conv' in name)
                                and param.requires_grad
                            ):
                                with torch.no_grad():
                                    param.data = (
                                        param.data
                                        + self.perturb * dummy_param.data
                                    )

                for cbp_handler in self.cbp_handlers:
                    self.cbp_recycled += cbp_handler.apply(self.optimizer)

            self._apply_redo(b_obs)

            if self.target_kl is not None:
                if approx_kl > self.target_kl:
                    break


        ### for logging
        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        self.explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y  # evaluates the critic
        self.entropy = entropy_loss.clone().item()

        # gradients for actor without considering entropy?

    @torch.no_grad()
    def _apply_redo(self, observations):
        """Adapt official RL fresh-batch recycling to completed PPO epochs.

Sample from this on-policy rollout (no replay buffer), then run the latest
network without drawing actions. Chunking bounds image activation memory.
CBP's minibatch statistics must not include this extra diagnostic forward.
"""
        if not self.redo_handlers:
            return
        due = [handler for handler in self.redo_handlers if handler.needs_activations]
        if due:
            capture_states = [
                (handler, handler.capture_enabled)
                for handler in self.cbp_handlers + self.redo_handlers
            ]
            try:
                for handler in self.cbp_handlers:
                    handler.set_capture_enabled(False)
                for handler in self.redo_handlers:
                    handler.features.clear()
                    handler.set_capture_enabled(handler in due)
                sample_count = min(self.intervention_samples, observations.shape[0])
                indices = torch.randperm(
                    observations.shape[0], device=observations.device
                )[:sample_count]
                for start in range(0, sample_count, self.minibatch_size):
                    self.agent_networks.forward_for_interventions(
                        observations[indices[start:start + self.minibatch_size]]
                    )
            except Exception:
                for handler in self.redo_handlers:
                    handler.features.clear()
                raise
            finally:
                for handler, enabled in capture_states:
                    handler.set_capture_enabled(enabled)

        stats = [handler.apply(self.optimizer) for handler in self.redo_handlers]
        stats = [item for item in stats if item]
        # Even if no unit was recycled, the next check must collect a new batch.
        for handler in self.redo_handlers:
            handler.features.clear()
        if stats:
            self.redo_checks += 1
            recycled = sum(item['recycled'] for item in stats)
            neurons = sum(item['neurons'] for item in stats)
            self.redo_recycled += recycled
            self.redo_dormant_ratio = recycled / neurons if neurons else 0.0

    def save_model(self, save_file_path):
        weights = self.agent_networks.state_dict()
        if self.spectral_regularizer is not None:
            # Preserve persistent singular directions alongside the model.
            weights = {
                'model_state_dict': weights,
                'spectral_regularizer_state': self.spectral_regularizer.state_dict(),
            }
        torch.save(weights, save_file_path)

    def load_model(self, save_file_path):
        '''Load model weights and optional Spectral state; accept legacy weights.'''
        saved = torch.load(save_file_path, map_location=self.device, weights_only=True)
        if 'model_state_dict' in saved:
            weights = saved['model_state_dict']
            spectral_state = saved.get('spectral_regularizer_state')
        else:
            weights, spectral_state = saved, None
        self.agent_networks.load_state_dict(weights)
        if self.spectral_regularizer is not None:
            if spectral_state is None:
                self.spectral_regularizer.reset_state()
            else:
                self.spectral_regularizer.load_state_dict(spectral_state)

    def _set_intervention_capture(self, enabled):
        for handler in self.cbp_handlers:
            # Training mode alone must not capture rollout/evaluation states.
            # begin_minibatch/end_minibatch delimit the only GnT observations.
            handler.set_capture_enabled(False)
        for handler in self.redo_handlers:
            handler.set_capture_enabled(False)

    def eval(self):
        self.mode = 'eval'
        self._set_intervention_capture(False)

    def train(self):
        self.mode = 'train'
        self._set_intervention_capture(True)

    def _cayley_logging_parameters(self, network):
        """Expose physical weights to legacy diagnostics, excluding coordinates."""
        from torch.nn.utils import parametrize

        gradients = dict(self.cayley_controller.named_effective_gradients())
        global_names = {id(module): name for name, module in self.agent_networks.named_modules()}
        scale = getattr(self, '_cayley_log_grad_scale', 1.0)
        result, seen = [], set()
        for name, module in network.named_modules():
            if 'parametrizations' in name.split('.'):
                continue
            prefix = name + '.' if name else ''
            if parametrize.is_parametrized(module, 'weight'):
                original = module.parametrizations.weight.original
                if id(original) not in seen:
                    seen.add(id(original))
                    weight = module.weight.detach().clone().requires_grad_(True)
                    gradient = gradients.get(global_names[id(module)] + '.weight')
                    weight.grad = (torch.zeros_like(weight) if gradient is None else gradient * scale)
                    result.append((prefix + 'weight', weight))
            for local_name, parameter in module.named_parameters(recurse=False):
                if id(parameter) in seen or not parameter.requires_grad:
                    continue
                seen.add(id(parameter))
                if parameter.grad is None:
                    proxy = parameter.detach().requires_grad_(True)
                    proxy.grad = torch.zeros_like(proxy)
                    parameter = proxy
                result.append((prefix + local_name, parameter))
        return result

    def get_log_quantities(self, lightweight=False):
        logged_values = {
            'cbp_recycled_neurons': self.cbp_recycled,
            'redo_recycled_neurons': self.redo_recycled,
            'redo_dormant_ratio': self.redo_dormant_ratio,
            'redo_checks': self.redo_checks,
        }
        if lightweight:
            return logged_values
        extra_layers = self.layer_norm
        with torch.no_grad():
            actor_parameters = (
                self._cayley_logging_parameters(self.agent_networks.actor_mean)
                if self.cayley else list(self.agent_networks.actor_mean.named_parameters())
            )
            critic_parameters = (
                self._cayley_logging_parameters(self.agent_networks.critic)
                if self.cayley else list(self.agent_networks.critic.named_parameters())
            )
            ### Save states for testing later

            ### gradient norm
            actor_grads = []
            for name, param in actor_parameters:
                if param.requires_grad:
                    actor_grads.append(param.grad.view(-1))
            actor_grads = torch.cat(actor_grads)
            actor_norm = torch.linalg.vector_norm(actor_grads, ord=2)

            critic_grads = []
            for name, param in critic_parameters:
                if param.requires_grad:
                    critic_grads.append(param.grad.view(-1))
            critic_grads = torch.cat(critic_grads)
            critic_norm = torch.linalg.vector_norm(critic_grads, ord=2)

            logged_values['actor_grad_norm'] = actor_norm.item()
            logged_values['critic_grad_norm'] = critic_norm.item()

            ### params and gradients singular values
            actor_gradient_singular_values = []
            actor_singular_values = []
            for name, param in actor_parameters:
                if 'weight' in name and 'linear' in name:
                    # print("SHAPE", torch.atleast_2d(param.grad).shape)
                    grad_singular_values = _safe_svd_singular_values(param.grad)
                    singular_values = _safe_svd_singular_values(param)

                    actor_gradient_singular_values.append(grad_singular_values.cpu().numpy())
                    actor_singular_values.append(singular_values.cpu().numpy())

            critic_gradient_singular_values = []
            critic_singular_values = []
            for name, param in critic_parameters:
                if 'weight' in name and 'linear' in name:
                    grad_singular_values = _safe_svd_singular_values(param.grad)
                    singular_values = _safe_svd_singular_values(param)

                    critic_gradient_singular_values.append(grad_singular_values.cpu().numpy())
                    critic_singular_values.append(singular_values.cpu().numpy())

            logged_values['actor_grad_singular_values'] = actor_gradient_singular_values
            logged_values['actor_param_singular_values'] = actor_singular_values
            logged_values['critic_grad_singular_values'] = critic_gradient_singular_values
            logged_values['critic_param_singular_values'] = critic_singular_values

            ### parameter and bias norms
            actor_weight_norms = []
            actor_bias_norms = []
            for name, param in actor_parameters:
                # print("ACTOR", name)
                if ('weight' in name or 'bias' in name) and param.requires_grad:
                    # print("ACTOR2", name)
                    if 'weight' in name:
                        param = torch.atleast_2d(param)
                        weight_norm = torch.linalg.matrix_norm(param, ord='fro')
                        actor_weight_norms.append(weight_norm.item())
                    elif 'bias' in name:
                        bias_norm = torch.linalg.vector_norm(param, ord=2)
                        actor_bias_norms.append(bias_norm.item())

            critic_weight_norms = []
            critic_bias_norms = []
            for name, param in critic_parameters:
                # print("ACTOR", name)
                if ('weight' in name or 'bias' in name) and param.requires_grad:
                    # print("ACTOR2", name)
                    if 'weight' in name:
                        param = torch.atleast_2d(param)
                        weight_norm = torch.linalg.matrix_norm(param, ord='fro')
                        critic_weight_norms.append(weight_norm.item())
                    elif 'bias' in name:
                        bias_norm = torch.linalg.vector_norm(param, ord=2)
                        critic_bias_norms.append(bias_norm.item())

            logged_values['actor_weight_norms'] = actor_weight_norms
            logged_values['actor_bias_norms'] = actor_bias_norms
            logged_values['critic_weight_norms'] = critic_weight_norms
            logged_values['critic_bias_norms'] = critic_bias_norms

            ### stable rank
            # compute stable rank, ratio of squared frobenius norm to squared spectral norm
            actor_stable_ranks = []
            for name, param in actor_parameters:
                # print("ACTOR", name)

                if 'weight' in name and 'linear' in name:
                    param = torch.atleast_2d(param)
                    stable_rank = (torch.linalg.matrix_norm(param, ord='fro') / torch.linalg.matrix_norm(param, ord=2)) **2
                    actor_stable_ranks.append(stable_rank.item())

            critic_stable_ranks = []
            for name, param in critic_parameters:
                if 'weight' in name and 'linear' in name:
                    param = torch.atleast_2d(param)
                    stable_rank = (torch.linalg.matrix_norm(param, ord='fro') / torch.linalg.matrix_norm(param, ord=2)) **2
                    critic_stable_ranks.append(stable_rank.item())

            logged_values['actor_matrix_stable_rank'] = actor_stable_ranks
            logged_values['critic_matrix_stable_rank'] = critic_stable_ranks

            ### cosine similarity
            actor_cosine_sim_per_layer = []
            for name, param in actor_parameters:
                if 'weight' in name and 'linear' in name:
                    # only consider the angle between vectors
                    # we normalize the weights row-wise and then regularize towards identity
                    normed_param = torch.nn.functional.normalize(param, dim=1)
                    cosine_sim = torch.norm(
                        torch.matmul(normed_param, normed_param.t()) - torch.eye(
                            param.shape[0], device=param.device, dtype=param.dtype
                        ),
                        p='fro') ** 2  # removed the diagonal entries

                    cosine_sim = cosine_sim / (param.shape[0]**2 - param.shape[0])  # avg over entries
                    actor_cosine_sim_per_layer.append(cosine_sim.item())

            critic_cosine_sim_per_layer = []
            for name, param in critic_parameters:
                if 'weight' in name and 'linear' in name:
                    # only consider the angle between vectors
                    # we normalize the weights row-wise and then regularize towards identity
                    normed_param = torch.nn.functional.normalize(param, dim=1)
                    cosine_sim = torch.norm(
                        torch.matmul(normed_param, normed_param.t()) - torch.eye(
                            param.shape[0], device=param.device, dtype=param.dtype
                        ),
                        p='fro') ** 2  # removed the diagonal entries
                    if (param.shape[0] ** 2 - param.shape[0]) != 0:
                        cosine_sim = cosine_sim / (param.shape[0]**2 - param.shape[0])  # avg over entries
                    critic_cosine_sim_per_layer.append(cosine_sim.item())
            logged_values['actor_cosine_sim'] = actor_cosine_sim_per_layer
            logged_values['critic_cosine_sim'] = critic_cosine_sim_per_layer

        return logged_values


def _safe_svd_singular_values(param):
    """Singular values via torch.svd; retry with a tiny jitter if gesdd fails
    to converge on repeated singular values (flat-spectrum orthogonal init)."""
    try:
        return torch.svd(torch.atleast_2d(param))[1]
    except Exception:
        return torch.svd(torch.atleast_2d(param + 1e-6 * torch.randn_like(param)))[1]


def orthogonal_layer_init(layer, gain=np.sqrt(2), bias_const=0.0):
    if gain is None:
        gain = np.sqrt(2)
    torch.nn.init.orthogonal_(layer.weight, gain)
    if layer.bias is not None:
        torch.nn.init.constant_(layer.bias, bias_const)
    return layer

def xavier_layer_init(layer, gain=1):
    if gain is None:
        gain = 1
    torch.nn.init.xavier_normal_(layer.weight, gain)
    if layer.bias is not None:
        torch.nn.init.constant_(layer.bias, 0.0)
    return layer

def xavier_uniform_layer_init(layer, gain=1):
    if gain is None:
        gain = 1
    torch.nn.init.xavier_uniform_(layer.weight, gain)
    if layer.bias is not None:
        torch.nn.init.constant_(layer.bias, 0.0)
    return layer

def kaiming_normal_layer_init(layer, gain=1):
    if gain is None:
        gain = 1
    torch.nn.init.kaiming_normal_(layer.weight, a=0, mode='fan_in', nonlinearity='relu')
    if gain != 1:
        with torch.no_grad():
            layer.weight.mul_(gain)
    if layer.bias is not None:
        torch.nn.init.constant_(layer.bias, 0.0)
    return layer

def kaiming_uniform_layer_init(layer, gain=1):
    if gain is None:
        gain = 1
    torch.nn.init.kaiming_uniform_(layer.weight, a=0, mode='fan_in', nonlinearity='relu')
    if gain != 1:
        with torch.no_grad():
            layer.weight.mul_(gain)
    if layer.bias is not None:
        torch.nn.init.constant_(layer.bias, 0.0)
    return layer

def uniform_layer_init(layer, gain=1):
    if gain is None:
        gain = 1
    fan_in = layer.weight.shape[1]
    bound = gain / (fan_in ** 0.5)
    torch.nn.init.uniform_(layer.weight, a=-bound, b=bound)
    if layer.bias is not None:
        torch.nn.init.constant_(layer.bias, 0.0)
    return layer

def normalized_uniform_layer_init(layer, gain=1):
    if gain is None:
        gain = 1
    torch.nn.init.uniform_(layer.weight, a=-1.0, b=1.0)
    with torch.no_grad():
        flat = layer.weight.reshape(layer.weight.shape[0], -1)
        norms = torch.linalg.vector_norm(flat, dim=1, keepdim=True).clamp_min(1e-12)
        flat.div_(norms).mul_(gain)
    if layer.bias is not None:
        torch.nn.init.constant_(layer.bias, 0.0)
    return layer


def _initialize_atari_output_layer(layer, weight_init, orthogonal_gain):
    """Initialize an Atari head consistently with its requested distribution."""
    if weight_init == 'orthogonal':
        nn.init.orthogonal_(layer.weight, gain=orthogonal_gain)
    elif weight_init == 'xavier':
        nn.init.xavier_uniform_(layer.weight, gain=1.0)
    else:
        raise ValueError(f"Unsupported Atari CNN initialization: {weight_init}")
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


class ImpalaResidualBlock(nn.Module):
    def __init__(self, channels, parseval_reg=0):
        super().__init__()
        conv_name = 'conv_orthog' if parseval_reg > 0 else 'conv'
        self.convolutions = nn.Sequential(OrderedDict([
            (f'{conv_name}_1', nn.Conv2d(channels, channels, 3, padding=1)),
            (f'{conv_name}_2', nn.Conv2d(channels, channels, 3, padding=1)),
        ]))

    def forward(self, x):
        residual = x
        x = torch.relu(x)
        x = self.convolutions[0](x)
        x = torch.relu(x)
        x = self.convolutions[1](x)
        return x + residual


class ImpalaBlock(nn.Module):
    def __init__(self, in_channels, out_channels, parseval_reg=0):
        super().__init__()
        conv_name = 'conv_orthog' if parseval_reg > 0 else 'conv'
        self.input_convolution = nn.Sequential(OrderedDict([
            (conv_name, nn.Conv2d(in_channels, out_channels, 3, padding=1)),
        ]))
        self.max_pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.residual_1 = ImpalaResidualBlock(out_channels, parseval_reg)
        self.residual_2 = ImpalaResidualBlock(out_channels, parseval_reg)

    def forward(self, x):
        x = self.input_convolution(x)
        x = self.max_pool(x)
        x = self.residual_1(x)
        return self.residual_2(x)


class ImpalaEncoder(nn.Module):
    """Shared IMPALA-CNN encoder from C-CHAIN, returning 256-d features."""

    def __init__(
        self,
        observation_shape,
        weight_init='xavier',
        parseval_reg=0,
        layer_norm=False,
        layer_norm_no_params=False,
    ):
        super().__init__()
        if len(observation_shape) != 3:
            raise ValueError(
                f"IMPALA expects CHW observations, got {observation_shape}"
            )

        in_channels = observation_shape[0]
        self.encoder = nn.Sequential(OrderedDict([
            ('impala_block_1', ImpalaBlock(in_channels, 16, parseval_reg)),
            ('impala_block_2', ImpalaBlock(16, 32, parseval_reg)),
            ('impala_block_3', ImpalaBlock(32, 32, parseval_reg)),
        ]))

        with torch.no_grad():
            dummy = torch.zeros((1, *observation_shape), dtype=torch.float32)
            flattened_size = int(self.encoder(dummy).numel())

        linear_name = 'linear_orthog_hidden' if parseval_reg > 0 else 'linear_hidden'
        self.hidden_linear = nn.Sequential(OrderedDict([
            (linear_name, nn.Linear(flattened_size, 256)),
        ]))
        self.pre_layer_norm = (
            nn.LayerNorm(flattened_size, elementwise_affine=not layer_norm_no_params)
            if layer_norm else None
        )
        self.post_layer_norm = (
            nn.LayerNorm(256, elementwise_affine=not layer_norm_no_params)
            if layer_norm else None
        )
        self.output_dim = 256

        for module in list(self.encoder.modules()) + list(self.hidden_linear.modules()):
            if not isinstance(module, (nn.Conv2d, nn.Linear)):
                continue
            if weight_init == 'xavier':
                nn.init.xavier_uniform_(module.weight, gain=1.0)
            elif weight_init == 'orthogonal':
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
            else:
                raise ValueError(f"Unsupported IMPALA initialization: {weight_init}")
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x):
        if x.ndim == 3:
            x = x.unsqueeze(0)
        x = self.encoder(x)
        if self.pre_layer_norm is None:
            x = torch.relu(x)
            x = torch.flatten(x, start_dim=1)
        else:
            x = torch.flatten(x, start_dim=1)
            x = torch.relu(self.pre_layer_norm(x))
        x = self.hidden_linear(x)
        if self.post_layer_norm is not None:
            x = self.post_layer_norm(x)
        x = torch.relu(x)
        return x


class AtariNatureEncoder(nn.Module):
    """Shared Nature CNN used by FAME's Atari PPO baseline."""

    def __init__(self, observation_shape, weight_init='orthogonal', parseval_reg=0):
        super().__init__()
        if tuple(observation_shape) != (4, 84, 84):
            raise ValueError(
                'Atari Nature CNN expects CHW observations with shape '
                f'(4, 84, 84), got {tuple(observation_shape)}'
            )

        conv_name = 'conv_orthog' if parseval_reg > 0 else 'conv'
        linear_name = (
            'linear_orthog_hidden' if parseval_reg > 0 else 'linear_hidden'
        )
        self.convolutions = nn.Sequential(OrderedDict([
            (f'{conv_name}_1', nn.Conv2d(4, 32, 8, stride=4)),
            ('relu_1', nn.ReLU()),
            (f'{conv_name}_2', nn.Conv2d(32, 64, 4, stride=2)),
            ('relu_2', nn.ReLU()),
            (f'{conv_name}_3', nn.Conv2d(64, 64, 3, stride=1)),
            ('relu_3', nn.ReLU()),
        ]))
        self.flatten = nn.Flatten()
        self.hidden = nn.Sequential(OrderedDict([
            (linear_name, nn.Linear(64 * 7 * 7, 512)),
            ('relu_hidden', nn.ReLU()),
        ]))

        for module in self.modules():
            if not isinstance(module, (nn.Conv2d, nn.Linear)):
                continue
            if weight_init == 'orthogonal':
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
            elif weight_init == 'xavier':
                nn.init.xavier_uniform_(module.weight, gain=1.0)
            else:
                raise ValueError(
                    f"Unsupported Atari CNN initialization: {weight_init}"
                )
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x):
        if x.ndim == 3:
            x = x.unsqueeze(0)
        return self.hidden(self.flatten(self.convolutions(x)))


class AgentNetworks(nn.Module):
    def __init__(self, env, network_type, weight_init='orthogonal', init_gain=None,
                 layer_norm=False, layer_norm_no_params=False, tsallis_ent_coef=None, rpo_alpha=0,
                 net_width=64, activation=None, parseval_reg=0, add_diag_layer=False,
                 input_scale=1, learnable_input_scale=False, project_weight_dim=None,
                 discrete_action_space=None):
        super().__init__()
        self.network_type = network_type  # mlp, impala, or atari
        self.tsallis_ent_coef = tsallis_ent_coef
        self.rpo_alpha = rpo_alpha
        self.weight_init = weight_init
        self.init_gain = init_gain
        self.net_width = net_width
        self.activation = activation
        self.parseval_reg = parseval_reg
        self.add_diag_layer = add_diag_layer
        self.input_scale = input_scale
        self.learnable_input_scale = learnable_input_scale
        self.project_weight_dim = project_weight_dim

        self.discrete_action_space = discrete_action_space

        # for k, v in locals().items():
        #     print(k, v)


        num_hidden = net_width

        output_size = env.action_space.n if discrete_action_space else np.prod(env.action_space.shape)

        if network_type.lower() == 'mlp':
            self.actor_mean, self.critic = self.build_network(env, num_hidden, layer_norm, layer_norm_no_params,
                                                              add_diag_layer, activation,
                                                              weight_init, init_gain, parseval_reg, input_scale,
                                                              learnable_input_scale, project_weight_dim,
                                                              discrete_action_space)
        elif network_type.lower() == 'impala':
            if not discrete_action_space:
                raise ValueError('The Procgen IMPALA CNN requires a discrete action space')
            self.impala_encoder = ImpalaEncoder(
                env.observation_space.shape,
                weight_init=weight_init,
                parseval_reg=parseval_reg,
                layer_norm=layer_norm,
                layer_norm_no_params=layer_norm_no_params,
            )
            self.actor_mean = nn.Sequential(OrderedDict([
                ('linear_output', nn.Linear(self.impala_encoder.output_dim, output_size)),
            ]))
            self.critic = nn.Sequential(OrderedDict([
                ('linear_output', nn.Linear(self.impala_encoder.output_dim, 1)),
            ]))
            # Match C-CHAIN: Xavier for the shared torso, then small policy and
            # unit-gain value heads initialized orthogonally.
            nn.init.orthogonal_(self.actor_mean.linear_output.weight, gain=0.01)
            nn.init.zeros_(self.actor_mean.linear_output.bias)
            nn.init.orthogonal_(self.critic.linear_output.weight, gain=1.0)
            nn.init.zeros_(self.critic.linear_output.bias)
        elif network_type.lower() == 'atari':
            if not discrete_action_space:
                raise ValueError('The Atari Nature CNN requires a discrete action space')
            if layer_norm:
                raise ValueError('FAME Atari PPO does not use layer normalization')
            self.atari_encoder = AtariNatureEncoder(
                env.observation_space.shape,
                weight_init=weight_init,
                parseval_reg=parseval_reg,
            )
            self.actor_mean = nn.Sequential(OrderedDict([
                ('linear_output', nn.Linear(512, output_size)),
            ]))
            self.critic = nn.Sequential(OrderedDict([
                ('linear_output', nn.Linear(512, 1)),
            ]))
            _initialize_atari_output_layer(
                self.actor_mean.linear_output, weight_init, orthogonal_gain=0.01
            )
            _initialize_atari_output_layer(
                self.critic.linear_output, weight_init, orthogonal_gain=1.0
            )
        else:
            raise ValueError(f"Unknown network_type '{network_type}'")

        self.actor_logstd = nn.Parameter(torch.zeros(1, output_size))

        # print("DISCRETE ACTIONS:", discrete_action_space)
        if discrete_action_space:  #  use the appropriate function to get actions
            if network_type.lower() == 'impala':
                self.get_action_and_value = self._get_action_and_value_impala
            elif network_type.lower() == 'atari':
                self.get_action_and_value = self._get_action_and_value_atari
            else:
                self.get_action_and_value = self._get_action_and_value_discrete
        else:
            self.get_action_and_value = self._get_action_and_value_continuous

    def get_value(self, x):
        if self.network_type.lower() == 'impala':
            return self.critic(self.impala_encoder(x))
        if self.network_type.lower() == 'atari':
            return self.critic(self.atari_encoder(x))
        return self.critic(x)

    def forward_for_interventions(self, x):
        """Visit both heads without sampling actions or evaluating densities."""
        if self.network_type.lower() == 'impala':
            x = self.impala_encoder(x)
        elif self.network_type.lower() == 'atari':
            x = self.atari_encoder(x)
        else:
            x = torch.atleast_2d(x)
        return self.actor_mean(x), self.critic(x)

    def regularization_networks(self):
        """Modules whose unique parameters receive plasticity penalties."""
        if self.network_type.lower() in ('impala', 'atari'):
            return (self,)
        return (self.actor_mean, self.critic)

    def intervention_networks(self):
        """Models observed and edited by CBP/ReDo handlers."""
        if self.network_type.lower() in ('impala', 'atari'):
            return (self,)
        return (self.actor_mean, self.critic)

    def feature_layer_pairs(self):
        """Describe shared image encoders and their branched output heads."""
        if self.network_type.lower() == 'impala':
            # Only expose transitions with a direct feature-to-weight edge.
            # IMPALA block inputs and residual conv2 outputs also flow through
            # identity additions, so treating all weighted modules as a simple
            # chain would let CBP/ReDo zero the wrong outgoing connections.
            pairs = []
            for block_name, block in self.impala_encoder.encoder.named_children():
                for residual_name in ('residual_1', 'residual_2'):
                    residual = getattr(block, residual_name)
                    convolutions = [
                        (
                            'impala_encoder.encoder.'
                            f'{block_name}.{residual_name}.convolutions.{name}',
                            module,
                        )
                        for name, module in residual.convolutions.named_children()
                    ]
                    pairs.append((convolutions[0], (convolutions[1],)))

            hidden_name, hidden = next(
                iter(self.impala_encoder.hidden_linear.named_children())
            )
            pairs.append((
                (f'impala_encoder.hidden_linear.{hidden_name}', hidden),
                (
                    ('actor_mean.linear_output', self.actor_mean.linear_output),
                    ('critic.linear_output', self.critic.linear_output),
                ),
            ))
            return tuple(pairs)

        if self.network_type.lower() != 'atari':
            raise AttributeError(
                'feature_layer_pairs is only defined for shared image encoders'
            )
        convolutions = self.atari_encoder.convolutions
        if self.parseval_reg > 0:
            hidden = self.atari_encoder.hidden.linear_orthog_hidden
        else:
            hidden = self.atari_encoder.hidden.linear_hidden
        return (
            (
                ('atari_encoder.convolutions.conv_1', convolutions[0]),
                (('atari_encoder.convolutions.conv_2', convolutions[2]),),
            ),
            (
                ('atari_encoder.convolutions.conv_2', convolutions[2]),
                (('atari_encoder.convolutions.conv_3', convolutions[4]),),
            ),
            (
                ('atari_encoder.convolutions.conv_3', convolutions[4]),
                (('atari_encoder.hidden.linear_hidden', hidden),),
            ),
            (
                ('atari_encoder.hidden.linear_hidden', hidden),
                (
                    ('actor_mean.linear_output', self.actor_mean.linear_output),
                    ('critic.linear_output', self.critic.linear_output),
                ),
            ),
        )


    def _get_action_and_value_continuous(self, x, action=None):
        # hmm add tsallis entropy?
        x = torch.atleast_2d(x)   # adds a batch dimension if there's only one

        action_mean = self.actor_mean(x)
        # print('x', x.shape)
        # print('action_mean', action_mean.shape)
        action_logstd = self.actor_logstd.expand_as(action_mean)
        action_std = torch.exp(action_logstd)
        probs = Normal(action_mean, action_std)
        if action is None:
            action = probs.sample()
            action = action.squeeze()  # not using vector env
            # print(action)
        else:
            if self.rpo_alpha > 0:  # RPO algorithm
                # sample again to add stochasticity, for the policy update
                z = torch.empty_like(action_mean).uniform_(-self.rpo_alpha, self.rpo_alpha)
                action_mean = action_mean + z
                probs = Normal(action_mean, action_std)
        # print(probs.log_prob(action))
        # print(probs.log_prob(action).shape)
        # quit()
        return action, probs.log_prob(action).sum(1), probs.entropy().sum(1), self.critic(x)


    def _get_action_and_value_discrete(self, x, action=None):
        # x = torch.atleast_2d(x)   # adds a batch dimension if there's only one

        logits = self.actor_mean(x)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()    #.squeeze()  # not using vector env

        return action, probs.log_prob(action), probs.entropy(), self.critic(x)

    def _get_action_and_value_impala(self, x, action=None):
        hidden = self.impala_encoder(x)
        logits = self.actor_mean(hidden)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(hidden)

    def _get_action_and_value_atari(self, x, action=None):
        hidden = self.atari_encoder(x)
        logits = self.actor_mean(hidden)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(hidden)


    def build_network(self, env, num_hidden, layer_norm, layer_norm_no_params, add_diag_layer,
                      activation, weight_init, init_gain, parseval_reg, input_scale, learnable_input_scale,
                      project_weight_dim, discrete_action_space):
        ''' '''
        if activation == 'tanh':
            activation_fn = nn.Tanh()
        elif activation == 'relu':
            activation_fn = nn.ReLU()
        elif activation == 'gelu':
            activation_fn = nn.GELU()
        elif activation == 'mish':
            activation_fn = nn.Mish()
        elif activation == 'leakyrelu':
            activation_fn = nn.LeakyReLU()
        elif activation == 'selu':
            activation_fn = nn.SELU()
        elif activation == 'silu':
            activation_fn = nn.SiLU()
        elif activation == 'groupsort':
            activation_fn = GroupSort(int(num_hidden / 2))
        elif activation == 'crelu':
            activation_fn = ConcatReLU()
        elif activation == 'identity' or activation is None:
            activation_fn = IdentityActivation()
        else:
            raise AssertionError('Invalid activation', activation)

        if weight_init == 'orthogonal':
            layer_init = orthogonal_layer_init
        elif weight_init == 'xavier':
            layer_init = xavier_layer_init
        elif weight_init == 'xavier_uniform':
            layer_init = xavier_uniform_layer_init
        elif weight_init == 'kaiming_normal':
            layer_init = kaiming_normal_layer_init
        elif weight_init == 'kaiming_uniform':
            layer_init = kaiming_uniform_layer_init
        elif weight_init == 'uniform':
            layer_init = uniform_layer_init
        elif weight_init == 'normalized_uniform':
            layer_init = normalized_uniform_layer_init
        else:
            raise AssertionError('weight_init is invalid:', weight_init)

        layer_name = 'linear_orthog' if parseval_reg > 0 else 'linear'

        if activation == 'crelu':
            assert num_hidden % 2 == 0
            num_hidden_out = int(num_hidden / 2)
        else:
            num_hidden_out = num_hidden

        actor_output_dim = env.action_space.n if discrete_action_space else np.prod(env.action_space.shape)

        if layer_norm:
            critic = nn.Sequential(OrderedDict([
                ('input_scale', ScaleLayer(input_scale, learnable_input_scale)),
                (f'{layer_name}_1', layer_init(nn.Linear(np.array(env.observation_space.shape).prod(), num_hidden_out), gain=init_gain)),
                ('layernorm_1', nn.LayerNorm(num_hidden_out, elementwise_affine=not layer_norm_no_params)),
                (f'{activation}_1', activation_fn),
                (f'{layer_name}_2', layer_init(nn.Linear(num_hidden, num_hidden_out), gain=init_gain)),
                ('layernorm_2', nn.LayerNorm(num_hidden_out, elementwise_affine=not layer_norm_no_params)),
                (f'{activation}_2',activation_fn),
                ('linear_output', layer_init(nn.Linear(num_hidden, 1), gain=1.0)),
            ]))
            actor_mean = nn.Sequential(OrderedDict( [
                ('input_scale', ScaleLayer(input_scale, learnable_input_scale)),
                (f'{layer_name}_1', layer_init(nn.Linear(np.array(env.observation_space.shape).prod(), num_hidden_out), gain=init_gain)),
                ('layernorm_1', nn.LayerNorm(num_hidden_out, elementwise_affine=not layer_norm_no_params)),
                (f'{activation}_1', activation_fn),
                (f'{layer_name}_2', layer_init(nn.Linear(num_hidden, num_hidden_out), gain=init_gain)),
                ('layernorm_2', nn.LayerNorm(num_hidden_out, elementwise_affine=not layer_norm_no_params)),
                (f'{activation}_2',activation_fn),
                ('linear_output', layer_init(nn.Linear(num_hidden, actor_output_dim), gain=0.01)),
            ]))
        elif add_diag_layer:
            critic = nn.Sequential(OrderedDict( [
                ('input_scale', ScaleLayer(input_scale, learnable_input_scale)),
                (f'{layer_name}_1', layer_init(nn.Linear(np.array(env.observation_space.shape).prod(), num_hidden_out), gain=init_gain)),
                ('diag_1', DiagLinear(num_hidden_out)),
                (f'{activation}_1', activation_fn),
                (f'{layer_name}_2', layer_init(nn.Linear(num_hidden, num_hidden_out), gain=init_gain)),
                ('diag_2', DiagLinear(num_hidden_out)),
                (f'{activation}_2',activation_fn),
                ('linear_output', layer_init(nn.Linear(num_hidden, 1), gain=1.0)),
            ]))
            actor_mean = nn.Sequential(OrderedDict( [
                ('input_scale', ScaleLayer(input_scale)),
                (f'{layer_name}_1', layer_init(nn.Linear(np.array(env.observation_space.shape).prod(), num_hidden_out), gain=init_gain)),
                ('diag_1', DiagLinear(num_hidden_out)),
                (f'{activation}_1', activation_fn),
                (f'{layer_name}_2', layer_init(nn.Linear(num_hidden, num_hidden_out), gain=init_gain)),
                ('diag_2', DiagLinear(num_hidden_out)),
                (f'{activation}_2',activation_fn),
                ('linear_output', layer_init(nn.Linear(num_hidden, actor_output_dim), gain=0.01)),
            ]))
        else:
            critic = nn.Sequential(OrderedDict( [
                ('input_scale', ScaleLayer(input_scale, learnable_input_scale)),
                (f'{layer_name}_1', layer_init(nn.Linear(np.array(env.observation_space.shape).prod(), num_hidden_out), gain=init_gain)),
                (f'{activation}_1', activation_fn),
                (f'{layer_name}_2', layer_init(nn.Linear(num_hidden, num_hidden_out), gain=init_gain)),
                (f'{activation}_2', activation_fn),
                ('linear_output', layer_init(nn.Linear(num_hidden, 1), gain=1.0)),
            ]))
            actor_mean = nn.Sequential(OrderedDict( [
                ('input_scale', ScaleLayer(input_scale, learnable_input_scale)),
                (f'{layer_name}_1', layer_init(nn.Linear(np.array(env.observation_space.shape).prod(), num_hidden_out), gain=init_gain)),
                (f'{activation}_1', activation_fn),
                (f'{layer_name}_2', layer_init(nn.Linear(num_hidden, num_hidden_out), gain=init_gain)),
                (f'{activation}_2', activation_fn),
                ('linear_output', layer_init(nn.Linear(num_hidden, actor_output_dim), gain=0.01)),
            ]))
        return actor_mean, critic
    

if __name__ == "__main__":

    from envs.gridworld_env import NineRoomsEnv
    env = NineRoomsEnv()
    layer_norm=True
    nets = AgentNetworks(env, layer_norm=layer_norm)

    for name, param in nets.critic.named_parameters():
        if 'weight' in name and param.requires_grad:
            if layer_norm and name[0] in ['1', '4']:
                continue  # have to skip layer norm's parameters

            last_layer = '6'
            # print(name, param.shape)
            if name[0] == last_layer:  # last layer
                scale = 1
            else:
                scale = 2  # sqrt(2)**2
            # weight matrices right multiply by their inputs
            # print(torch.norm(torch.matmul(param, param.t()) - scale* torch.eye(param.shape[0]), p='fro')**2)
                # print(torch.matmul(param, param.t()))

            # extract weights this way
            # only regularize the weights but not the biases
            # (is that correct?)
    #
    # print('second)')
    # for key, item in nets.actor.state_dict().items():
    #     print(key, item.shape)
