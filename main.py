###
# 
#
#
###


import torch 
import numpy as np

import argparse
import csv
import json
import random
import re
import time
import sys, os

from redo_protocol import REDO_PROTOCOL
from run_config import save_run_configuration
from alignment_protocol import alignment_protocol, CBP_PROTOCOL, SPECTRAL_PROTOCOL
from training_progress import TrainingProgressLogger


def _parse_bool(value):
    """Parse value-taking boolean CLI flags without treating 'False' as true."""
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in ('true', '1', 'yes', 'y', 'on'):
        return True
    if normalized in ('false', '0', 'no', 'n', 'off'):
        return False
    raise argparse.ArgumentTypeError('expected True or False')


def _installed_package_version(distribution):
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version(distribution)
    except PackageNotFoundError:
        return None


def _metaworld_environment_metadata(env, args):
    """Record effective wrapper settings without treating sequence IDs as a protocol."""
    task_steps = int(env.change_freq)
    run_steps = int(args.num_steps)
    return {
        'metaworld_version': _installed_package_version('metaworld'),
        'mujoco_version': _installed_package_version('mujoco'),
        'gymnasium_version': _installed_package_version('gymnasium'),
        'metaworld_api_version': getattr(sys.modules.get(type(env).__module__), 'version', None),
        'normalize_obs': env.normalize_obs,
        'normalize_avg_coef': float(env.normalize_avg_coef),
        'normalize_rewards': bool(env.normalize_rewards),
        'reset_obs_stats': bool(env.reset_obs_stats),
        'goal_hidden': env.goal_str == '-goal-hidden',
        'change_when_solved': bool(env.change_when_solved),
        'change_freq': task_steps,
        'num_steps': run_steps,
        'num_tasks': (None if env.change_when_solved else
                      (run_steps + task_steps - 1) // task_steps),
        'eval_freq': int(args.eval_freq),
        'task_eval_episodes': int(args.task_eval_episodes),
        'test_run': bool(args.test_run),
    }


def _resolve_activation_and_intervention_defaults(args, parser):
    """Apply benchmark activation policy and resolve intervention timing."""
    env_name = args.env.lower()
    is_metaworld = 'metaworld' in env_name
    if is_metaworld:
        # This benchmark uses the same tanh protocol for every algorithm,
        # including ISO and runs that explicitly request another activation.
        args.net_activation = 'tanh'
    elif 'procgen' in env_name or 'atari' in env_name:
        # The reference PPO encoders use ReLU for every method. The benchmark
        # takes precedence over algorithm presets and explicit activation flags.
        args.net_activation = 'relu'
    elif (
        args.algorithm in ('iso', 'dynamical_isometry')
        or (args.iso_reg is not None and args.iso_reg > 0)
    ):
        # Leave the existing ISO preset outside these three benchmarks intact.
        args.net_activation = 'relu'

    if args.redo_period is None:
        args.redo_period = 10 if is_metaworld else 1
    if args.redo_period <= 0:
        parser.error('--redo_period must be a positive integer')


def _validate_atari_step_frequencies(
    save_freq, eval_freq, step_increment, save_model_freq=-1
):
    """Ensure modulo-based Atari schedules are reachable by vector steps."""
    step_increment = int(step_increment)
    save_freq = int(save_freq)
    eval_freq = int(eval_freq)
    if save_freq <= 0:
        raise ValueError('--save_freq must be positive for Atari')
    if save_freq % step_increment != 0:
        raise ValueError(
            f'--save_freq ({save_freq}) must be divisible by the Atari '
            f'vector step increment ({step_increment})'
        )
    if eval_freq > 0 and eval_freq % step_increment != 0:
        raise ValueError(
            f'--eval_freq ({eval_freq}) must be 0 or divisible by the Atari '
            f'vector step increment ({step_increment})'
        )
    save_model_freq = int(save_model_freq)
    if save_model_freq > 0 and save_model_freq % step_increment != 0:
        raise ValueError(
            f'--save_model_freq ({save_model_freq}) must be negative or '
            f'divisible by the Atari vector step increment ({step_increment})'
        )

class ConfigDictConverter:
    def __init__(self, config_dict):
        '''
        This class takes a config_dict which contains all the variables needed to do one run
        and converts it into the variables needed to run the RL experiments
        We assume that the config file has certain variables and is organized in the proper way
        For the env and agent parameters, we will pass config_dict on to them and assume that they handle it properly
        Note that we *cannot* use the same variable names for env and agent parameters. If the agent or env expect the
        same name, we will need to write it down different in the config file and then convert here

        Attributes:
        agent_dict:
        env_dict:
        '''
        # Improvement: possible to split agent and env parameters here. That is this class contains
        # two dicts for agent_parameters and env_parameters.
        # This would help with passing only the required arguments for envs that are already created (e.g gym)
        # Also, it could help with dealing with parameters that have the same name but are different for agent and env

        self.config_dict = config_dict.copy()

        # training shouldn't need these variables
        if 'num_repeats' in self.config_dict.keys():
            del self.config_dict['num_repeats']
        if 'num_runs_per_group' in self.config_dict.keys():
            del self.config_dict['num_runs_per_group']

        self.agent_dict = self.config_dict.copy()
        self.env_dict = self.config_dict.copy()

        # TODO remove maybe?
        self.repeat_idx = config_dict['repeat_idx']  

        # algorithm
        # for RL
        if config_dict['base_algorithm'].lower() in ('ppo_agent', 'ppo_agent_metaworld'):
            agent = config_dict['base_algorithm'].lower()

            if agent == 'ppo_agent':
                from agent import PPO_Agent

                self.agent_class = PPO_Agent
                agent_key_lst = ['base_algorithm', 'device',
                                 'learning_rate', 'num_envs', 'rollout_num_steps', 'anneal_lr', 'gamma',
                                 'gae_lambda', 'num_minibatches', 'minibatch_size', 'update_epochs', 'norm_adv',
                                 'clip_coef', 'clip_vloss', 'ent_coef', 'vf_coef', 'max_grad_norm', 'target_kl',
                                 'weight_decay', 'adam_eps', 'adam_beta2', 'tuned_adam', 'adam_rms', 'adam_rms_constant', 'hyperball',
                                 'layer_norm', 'layer_norm_no_params',
                                 'parseval_reg', 'parseval_num_groups',
                                 'iso_reg',
                                 'spectral_reg', 'spectral_reg_k', 'spectral_reg_power_iterations', 'init_spectrum_reg',
                                 'pion', 'pion_rms_constant', 'pion_exponential', 'pion_init', 'pion_init_gain', 'pion_init_std', 'pion_mode', 'pion_grad_preprocess', 'pion_norm_mode', 'pion_rho', 'pion_spectrum_mode', 'pion_sigma_min', 'pion_sigma_max', 'pion_spectral_clip_alpha', 'pion_spectral_clip_every', 'pion_head_lr', 'pion_clip_lr', 'bcd_pion', 'bcd_mode', 'bcd_couple', 'bcd_sigma_min', 'bcd_sigma_max', 'bcd_spectrum_lr', 'bcd_spectrum_every', 'bcd_rho_max', 'bcd_couple_lr', 'bcd_couple_every',
                                 'cayley', 'cayley_learning_rate', 'cayley_init', 'cayley_init_gain', 'cayley_init_std',
                                 'tsallis_entropy', 'l2_init', 'group_sort', 'weight_init', 'init_gain',
                                 'cbp_replacement_rate', 'cbp_maturity_threshold', 'cbp_decay_rate',
                                 'redo_threshold', 'redo_period', 'intervention_samples',
                                 'perturb', 'perturb_dist',
                                 'net_width', 'net_activation', 'network_type', 'add_diag_layer',
                                 'parseval_norm', 'parseval_last_layer', 'rpo_alpha',
                                 'perturb_rotate', 'regen', 'regen_wasserstein',
                                 'input_scale', 'learnable_input_scale', 'seed']
                
            elif agent == 'ppo_agent_metaworld':
                from agent import PPO_Agent
                self.agent_class = PPO_Agent
                agent_key_lst = ['base_algorithm', 'device', 'seed',
                                 'learning_rate', 'num_envs', 'rollout_num_steps', 'gamma',
                                 'gae_lambda', 'num_minibatches', 'minibatch_size', 'update_epochs', 'norm_adv',
                                 'clip_coef', 'clip_vloss', 'ent_coef', 'vf_coef', 'max_grad_norm', 'target_kl',
                                 'weight_decay', 'adam_eps', 'adam_beta2', 'tuned_adam', 'adam_rms', 'adam_rms_constant', 'hyperball',
                                 'layer_norm','layer_norm_no_params',
                                 'network_type', 'add_diag_layer',
                                 'parseval_reg', 'parseval_norm', 'parseval_num_groups',
                                 'iso_reg',
                                 'spectral_reg', 'spectral_reg_k', 'spectral_reg_power_iterations', 'init_spectrum_reg',
                                 'pion', 'pion_rms_constant', 'pion_exponential', 'pion_init', 'pion_init_gain', 'pion_init_std', 'pion_mode', 'pion_grad_preprocess', 'pion_norm_mode', 'pion_rho', 'pion_spectrum_mode', 'pion_sigma_min', 'pion_sigma_max', 'pion_spectral_clip_alpha', 'pion_spectral_clip_every', 'pion_head_lr', 'pion_clip_lr', 'bcd_pion', 'bcd_mode', 'bcd_couple', 'bcd_sigma_min', 'bcd_sigma_max', 'bcd_spectrum_lr', 'bcd_spectrum_every', 'bcd_rho_max', 'bcd_couple_lr', 'bcd_couple_every',
                                 'cayley', 'cayley_learning_rate', 'cayley_init', 'cayley_init_gain', 'cayley_init_std',
                                 'l2_init',
                                 "parseval_last_layer", "rpo_alpha", 'weight_init', 'init_gain',
                                 'cbp_replacement_rate', 'cbp_maturity_threshold', 'cbp_decay_rate',
                                 'redo_threshold', 'redo_period', 'intervention_samples',
                                 'perturb', 'perturb_dist', 'perturb_rotate', 'regen', 'regen_wasserstein',
                                 'net_width', 'net_activation',
                                 'input_scale', 'learnable_input_scale'
                                 ] 
        else:
            raise AssertionError('Invalid algorithm', config_dict['base_algorithm'])

        self.agent_dict = {k: v for k, v in self.agent_dict.items() if k in agent_key_lst}
        print('agent_dict keys', self.agent_dict.keys())

        # environment
        # reinforcement learning
        if 'atari' in config_dict['env'].lower():
            import envs.atari_env

            self.env_class = envs.atari_env.AtariSequenceEnv
            env_key_lst = [
                'env', 'seed', 'change_freq',
                'atari_game', 'atari_start_mode', 'atari_num_tasks',
                'atari_num_envs', 'atari_base_frameskip',
                'atari_frame_skip', 'atari_noop_max',
                'atari_eval_max_steps',
            ]
            env_name = config_dict['env'].lower()
            if env_name.startswith('atari_') and len(env_name) > len('atari_'):
                self.env_dict['atari_game'] = env_name[len('atari_'):]
            self.env_dict = {
                k: v for k, v in self.env_dict.items() if k in env_key_lst
            }
            self.env_dict['env_type'] = 'rl'

        elif 'procgen' in config_dict['env'].lower():
            import envs.procgen_env

            self.env_class = envs.procgen_env.ProcgenSequenceEnv
            env_key_lst = [
                'env', 'seed', 'change_freq',
                'procgen_env_name', 'procgen_start_level',
                'procgen_num_levels', 'procgen_distribution_mode',
                'procgen_reward_gamma', 'procgen_reward_norm_reset_period',
            ]
            env_name = config_dict['env'].lower()
            if env_name.startswith('procgen_') and len(env_name) > len('procgen_'):
                self.env_dict['procgen_env_name'] = env_name[len('procgen_'):]
            self.env_dict = {
                k: v for k, v in self.env_dict.items() if k in env_key_lst
            }
            self.env_dict['env_type'] = 'rl'

        elif 'gridworld' in config_dict['env'].lower():
            env = config_dict['env'].lower()
            env_key_lst = ['env', 'seed', 'change_freq', 'reward_type', 'include_goal_obs',
                           'image_obs', 'time_limit', 'flatten_obs', 'non_sparse_obs', 'hard_exploration',
                           'two_hot_state', 'capture_video', 'save_name']
            import envs.gridworld_env

            if env == 'gridworld_oneroom':
                self.env_class = envs.gridworld_env.GridWorldEnv 
            elif env == 'gridworld_ninerooms':
                self.env_class = envs.gridworld_env.NineRoomsEnvWrapper

            self.env_dict = {k: v for k, v in self.env_dict.items() if k in env_key_lst}
            self.env_dict['env_type'] = 'rl'

        # elif 'gym' in config_dict['env'].lower():
        #     # we only need to give env_id since state and action spaces are inferred from the environment after
        #     # when the env is passed to the agent at init
        #     self.env_class = EnvsRL.GymPPOContinuousControl

        #     env_key_lst = ['env', 'env_id', 'seed', 'capture_video', 'save_name']
        #     env = config_dict['env'].lower()
        #     if env == 'gym_hopper':
        #         self.env_dict['env_id'] = "Hopper-v4"
        #     elif env == 'gym_ant':
        #         self.env_dict['env_id'] = "Ant-v4"
        #     elif env == 'gym_halfcheetah':
        #         self.env_dict['env_id'] = "HalfCheetah-v4"
        #     elif env == 'gym_humanoidstandup':
        #         self.env_dict['env_id'] = "HumanoidStandup-v4"
        #     elif env == 'gym_humanoid':
        #         self.env_dict['env_id'] = "Humanoid-v4"
        #     elif env == 'gym_inverteddoublependulum':
        #         self.env_dict['env_id'] = "InvertedDoublePendulum-v4"
        #     elif env == 'gym_invertedpendulum':
        #         self.env_dict['env_id'] = "InvertedPendulum-v4"
        #     elif env == 'gym_reacher':
        #         self.env_dict['env_id'] = "Reacher-v4"
        #     elif env == 'gym_pusher':
        #         self.env_dict['env_id'] = "Pusher-v4"
        #     elif env == 'gym_swimmer':
        #         self.env_dict['env_id'] = "Swimmer-v4"
        #     elif env == 'gym_walker2d':
        #         self.env_dict['env_id'] = "Walker2d-v4"

        #     self.env_dict = {k: v for k, v in self.env_dict.items() if k in env_key_lst}
        #     self.env_dict['env_type'] = 'rl'


        elif 'carl_' in config_dict['env'].lower():
            import envs.carl_env
            # we expect the 'env' to be e.g. "carl_sequence_dmcwalker_3" (for sequences of tasks)
            #  or "carl_dmcwalker" (for single task)
            # if config_dict['env'].lower()[:13] == 'carl_sequence_': 
            if "sequence" in config_dict['env'].lower():
                self.env_class = envs.carl_env.CARLSequence
                base_task_name = config_dict['env'].lower()[14:]  # e.g. could be dmcwalker_3
            else:
                self.env_class = envs.carl_env.CARLSingleEnv
                base_task_name = config_dict['env'].lower()[5:]

            env_key_lst = ['env', 'base_task_name', 'seed', 'goal_hidden', 'normalize_obs', 'normalize_rewards',
                           'capture_video', 'save_name', 'change_freq', 'env_sequence',
                           'obs_drift_mean', 'obs_drift_std', 'obs_scale_drift', 'obs_noise_std', 'normalize_avg_coef',
                           'reset_obs_stats', 'change_when_solved']

            self.env_dict['base_task_name'] = base_task_name  # e.g. "carl_sequence_walker" or "carl_acrobot"

            temp_dict = {k: v for k, v in self.env_dict.items() if k in env_key_lst}
            temp_dict.update({k:v for k,v in self.env_dict.items() if k[:5] == "carl_"})  # also add context vars like "carl_gravity"
            self.env_dict = temp_dict
            self.env_dict['env_type'] = 'rl'

        elif 'metaworld' in config_dict['env'].lower():
            import envs.metaworld_env
            self.env_class = envs.metaworld_env.MetaWorldSingleEnvSequence

            env_key_lst = ['env', 'base_task_name', 'seed', 'goal_hidden', 'normalize_obs', 'normalize_rewards',
                           'capture_video', 'save_name', 'change_freq', 'env_sequence',
                           'obs_drift_mean', 'obs_drift_std', 'obs_scale_drift', 'obs_noise_std', 'normalize_avg_coef',
                           'reset_obs_stats', 'change_when_solved']
            env = config_dict['env'].lower()

            if env[0:19] == 'metaworld_sequence_':  # e.g. 'metaworld_sequence_reach'
                if env[19:22] == 'set': # e.g. "metaworld_sequence_set1"
                    self.env_dict['env_sequence'] = env[19:]  # e.g. "set1"
                else:
                    self.env_dict['base_task_name'] = f'{env[19:]}-v3'

            self.env_dict = {k: v for k, v in self.env_dict.items() if k in env_key_lst}
            self.env_dict['env_type'] = 'rl'

        else:
            raise AssertionError("config dict converter: env doesn't match" + config_dict['env'])

        print('env_dict keys', self.env_dict.keys())

        # Other params
        gpu_id = self.config_dict.get('gpu_id', 0)
        self.agent_dict['device'] = f'cuda:{gpu_id}' if torch.cuda.is_available() else 'cpu'

        # Each repeat gets a distinct training/environment seed.
        run_seed = int(self.config_dict.get('seed', 1)) + self.repeat_idx
        self.env_dict['seed'] = run_seed
        if 'seed' in self.agent_dict:
            self.agent_dict['seed'] = run_seed


        # local run
        if 'local_run' in self.config_dict and self.config_dict['local_run']:
            self.env_dict['local_run'] = True
        else:
            self.env_dict['local_run'] = False


import pickle
from collections import defaultdict
class RLLogger:
    RUN_METADATA_COLUMNS = [
        'experiment_id', 'experiment_label', 'algorithm',
        'sweep_parameter', 'sweep_value', 'resolved_hyperparameters', 'seed',
    ]

    def __init__(self, save_freq, save_model_freq=None, config_idx=0):
        self.metrics = defaultdict(list)
        self.save_freq = save_freq
        self.save_model_freq = save_model_freq  # how often to save the model checkpoints (less frequent usually)

    def save_metrics(self, option, agent=None, loss=None, episode_return=None, save_path="", save_tag="", *args,
                     **kwargs):
        # save model
        if option == 'standard':
            self.metrics['loss'].append(loss)
            for k, v in kwargs.items():
                self.metrics[k].append(v)
        elif option == 'episode':
            self.metrics['return'].append(episode_return)
            for k, v in kwargs.items():
                self.metrics[k].append(v)
        elif option == 'eval':
            # eval_return
            for k, v in kwargs.items():
                self.metrics[k].append(v)
        elif option == 'model':
            model_dir = os.path.join(save_path, 'models')
            os.makedirs(model_dir, exist_ok=True)
            agent.save_model(
                os.path.join(
                    model_dir,
                    f'model_{save_tag}_{kwargs.get("total_num_steps")}.pyt',
                )
            )
            print('saved agent')
        elif option == 'states':
            states = kwargs['states']
            import torch
            model_dir = os.path.join(save_path, 'models')
            os.makedirs(model_dir, exist_ok=True)
            torch.save(
                states,
                os.path.join(
                    model_dir,
                    f'states_{save_tag}_{kwargs.get("total_num_steps")}.pt',
                ),
            )
            print('saved states')

    def reset(self):
        self.metrics = defaultdict(list)

    def _run_metadata(self):
        def first(key, default=''):
            values = self.metrics.get(key, [])
            return values[0] if values else default

        return {
            'experiment_id': first('experiment_id'),
            'experiment_label': first('experiment_label'),
            'algorithm': first('algorithm'),
            'sweep_parameter': first('sweep_parameter'),
            'sweep_value': first('sweep_value'),
            'resolved_hyperparameters': json.dumps(
                first('resolved_hyperparameters', {}), sort_keys=True
            ),
            'seed': first('run_seed'),
        }

    def record_task_performance(
        self,
        task_id,
        task_name,
        total_num_steps,
        evaluation_metrics,
        num_samples,
        episode_returns=None,
        episode_lengths=None,
    ):
        """Store one explicit task-end performance result."""
        mean_success = evaluation_metrics.get('mean_eval_success', np.nan)
        if np.isfinite(mean_success):
            metric_name = 'mean_eval_success'
        elif 'mean_eval_return' in evaluation_metrics:
            metric_name = 'mean_eval_return'
        else:
            raise ValueError(
                'Task performance requires mean_eval_success or mean_eval_return'
            )

        self.metrics['task_end_task_id'].append(int(task_id))
        self.metrics['task_end_task_name'].append(str(task_name))
        self.metrics['task_end_step'].append(int(total_num_steps))
        self.metrics['task_end_metric'].append(metric_name)
        self.metrics['task_end_performance'].append(
            float(evaluation_metrics[metric_name])
        )
        self.metrics['task_end_num_samples'].append(int(num_samples))
        self.metrics['task_end_mean_return'].append(
            float(evaluation_metrics.get('mean_eval_return', np.nan))
        )
        self.metrics['task_end_std_return'].append(
            float(evaluation_metrics.get('std_eval_return', np.nan))
        )
        self.metrics['task_end_mean_success'].append(
            float(evaluation_metrics.get('mean_eval_success', np.nan))
        )
        self.metrics['task_end_online_return_mean_5'].append(
            float(evaluation_metrics.get('online_return_mean_5_at_task_end', np.nan))
        )
        self.metrics['task_end_online_return_min_5'].append(
            float(evaluation_metrics.get('online_return_min_5_at_task_end', np.nan))
        )
        self.metrics['task_end_online_return_max_5'].append(
            float(evaluation_metrics.get('online_return_max_5_at_task_end', np.nan))
        )
        self.metrics['task_end_episode_returns'].append(
            [
                float(value)
                for value in (
                    [] if episode_returns is None else episode_returns
                )
            ]
        )
        self.metrics['task_end_episode_lengths'].append(
            [
                int(value)
                for value in (
                    [] if episode_lengths is None else episode_lengths
                )
            ]
        )

    def finalize_task_performance(self, change_freq, num_steps):
        """Create missing task summaries from the final half of eval points.

        Procgen emits exact boundary evaluations and therefore reaches this
        method with task summaries already populated. Older environments did
        not expose a boundary event, so their summaries retain the plotting
        convention already used by this repository: average the last 50% of
        periodic evaluations belonging to each task.
        """
        if self.metrics.get('task_end_performance'):
            self.print_task_performance()
            return

        metric_name = None
        if self.metrics.get('mean_eval_success'):
            metric_name = 'mean_eval_success'
        elif self.metrics.get('mean_eval_return'):
            metric_name = 'mean_eval_return'
        if metric_name is None:
            print('No evaluation samples were available for task performance.')
            return

        values = self.metrics[metric_name]
        steps = self.metrics.get('eval_step', list(range(len(values))))
        task_ids = self.metrics.get('eval_task_id')
        task_names = self.metrics.get('eval_task_name')
        if not task_ids or len(task_ids) != len(values):
            task_count = max(1, int(np.ceil(num_steps / change_freq)))
            task_ids = [
                min(int(step // change_freq) + 1, task_count) for step in steps
            ]
        if not task_names or len(task_names) != len(values):
            task_names = [f'task_{task_id}' for task_id in task_ids]

        task_count = max(1, int(np.ceil(num_steps / change_freq)))
        for task_id in dict.fromkeys(task_ids):
            # Some legacy environments construct the next task on the final
            # transition. Its evaluation is outside the requested sequence.
            if int(task_id) < 1 or int(task_id) > task_count:
                continue
            indices = [i for i, value in enumerate(task_ids) if value == task_id]
            task_values = [float(values[i]) for i in indices]
            final_half = task_values[len(task_values) // 2 :]
            task_metrics = {
                metric_name: float(np.mean(final_half)),
                'mean_eval_return': (
                    float(np.mean(final_half))
                    if metric_name == 'mean_eval_return' else np.nan
                ),
                'std_eval_return': (
                    float(np.std(final_half, ddof=1))
                    if metric_name == 'mean_eval_return' and len(final_half) > 1
                    else 0.0 if metric_name == 'mean_eval_return' else np.nan
                ),
                'mean_eval_success': (
                    float(np.mean(final_half))
                    if metric_name == 'mean_eval_success' else np.nan
                ),
            }
            final_index = indices[-1]
            self.record_task_performance(
                task_id=task_id,
                task_name=task_names[final_index],
                total_num_steps=steps[final_index],
                evaluation_metrics=task_metrics,
                num_samples=len(final_half),
            )

        self.print_task_performance()

    def print_task_performance(self):
        performances = self.metrics.get('task_end_performance', [])
        if not performances:
            return
        print('Task-end performance summary')
        for index, (task_id, task_name, step, metric, performance) in enumerate(zip(
            self.metrics['task_end_task_id'],
            self.metrics['task_end_task_name'],
            self.metrics['task_end_step'],
            self.metrics['task_end_metric'],
            performances,
        )):
            message = (
                f'  task={task_id} name={task_name} step={step} '
                f'{metric}={performance:.6f}'
            )
            online_mean = self.metrics['task_end_online_return_mean_5'][index]
            if np.isfinite(online_mean):
                message += f' online_return_mean_5={online_mean:.6f}'
            print(message)
        print(f'  overall_mean={float(np.mean(performances)):.6f}')

    def _save_task_performance_csv(self, save_path, save_tag):
        performances = self.metrics.get('task_end_performance', [])
        if not performances:
            return
        metadata = self._run_metadata()
        columns = self.RUN_METADATA_COLUMNS + [
            'task_id', 'task_name', 'step', 'metric', 'performance',
            'num_samples', 'mean_return', 'std_return', 'mean_success',
            'online_return_mean_5', 'online_return_min_5',
            'online_return_max_5',
        ]
        output_path = os.path.join(save_path, f'performance_{save_tag}.csv')
        with open(output_path, 'w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            for index, performance in enumerate(performances):
                writer.writerow({
                    **metadata,
                    'task_id': self.metrics['task_end_task_id'][index],
                    'task_name': self.metrics['task_end_task_name'][index],
                    'step': self.metrics['task_end_step'][index],
                    'metric': self.metrics['task_end_metric'][index],
                    'performance': performance,
                    'num_samples': self.metrics['task_end_num_samples'][index],
                    'mean_return': self.metrics['task_end_mean_return'][index],
                    'std_return': self.metrics['task_end_std_return'][index],
                    'mean_success': self.metrics['task_end_mean_success'][index],
                    'online_return_mean_5': self.metrics['task_end_online_return_mean_5'][index],
                    'online_return_min_5': self.metrics['task_end_online_return_min_5'][index],
                    'online_return_max_5': self.metrics['task_end_online_return_max_5'][index],
                })
            writer.writerow({
                **metadata,
                'task_id': 'overall',
                'metric': self.metrics['task_end_metric'][-1],
                'performance': float(np.mean(performances)),
                'num_samples': int(np.sum(self.metrics['task_end_num_samples'])),
            })

    def _save_training_episodes_csv(self, save_path, save_tag):
        """Write every completed online episode with its owning task."""
        episode_returns = self.metrics.get('return', [])
        if not episode_returns:
            return

        output_path = os.path.join(save_path, f'episodes_{save_tag}.csv')
        metadata = self._run_metadata()
        columns = self.RUN_METADATA_COLUMNS + [
            'episode_index', 'task_episode_index', 'task_id',
            'task_name', 'step', 'episode_return', 'episode_length',
        ]
        task_episode_counts = defaultdict(int)
        def metric_at(key, index, default=''):
            values = self.metrics.get(key, [])
            return values[index] if index < len(values) else default

        with open(output_path, 'w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            for index, episode_return in enumerate(episode_returns):
                task_id = metric_at('episode_task_id', index, None)
                task_episode_counts[task_id] += 1
                writer.writerow({
                    **metadata,
                    'episode_index': index + 1,
                    'task_episode_index': task_episode_counts[task_id],
                    'task_id': task_id,
                    'task_name': metric_at('episode_task_name', index),
                    'step': metric_at('step', index),
                    'episode_return': float(episode_return),
                    'episode_length': metric_at('episode_length', index),
                })

    def _save_task_evaluation_episodes_csv(self, save_path, save_tag):
        """Write the individual raw-return episodes used at task boundaries."""
        all_returns = self.metrics.get('task_end_episode_returns', [])
        if not any(all_returns):
            return

        output_path = os.path.join(
            save_path, f'task_eval_episodes_{save_tag}.csv'
        )
        metadata = self._run_metadata()
        columns = self.RUN_METADATA_COLUMNS + [
            'task_id', 'task_name', 'step', 'eval_episode_index',
            'episode_return', 'episode_length',
        ]
        with open(output_path, 'w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            for task_index, episode_returns in enumerate(all_returns):
                episode_lengths = self.metrics.get(
                    'task_end_episode_lengths', []
                )
                episode_lengths = (
                    episode_lengths[task_index]
                    if task_index < len(episode_lengths) else []
                )
                for episode_index, episode_return in enumerate(episode_returns):
                    writer.writerow({
                        **metadata,
                        'task_id': self.metrics['task_end_task_id'][task_index],
                        'task_name': self.metrics['task_end_task_name'][task_index],
                        'step': self.metrics['task_end_step'][task_index],
                        'eval_episode_index': episode_index + 1,
                        'episode_return': float(episode_return),
                        'episode_length': (
                            episode_lengths[episode_index]
                            if episode_index < len(episode_lengths) else ''
                        ),
                    })

    def save_to_file(self, save_path, save_tag):
        os.makedirs(save_path, exist_ok=True)

        # np.save(save_path + f'data_{save_tag}.npy', self.metrics)
        output_path = os.path.join(save_path, f'data_{save_tag}.pkl')
        temporary_path = output_path + '.tmp'
        with open(temporary_path, 'wb') as file:
            pickle.dump(self.metrics, file, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary_path, output_path)
        # CSV 生成已关闭（内存占用大，画图只用 pkl；见 no-csv-preference）
        # self._save_task_performance_csv(save_path, save_tag)
        # self._save_training_episodes_csv(save_path, save_tag)
        # self._save_task_evaluation_episodes_csv(save_path, save_tag)

    def plot_summary(self):
        ''' Prints averages of the metrics '''
        ...


def _summarize_evaluation(eval_results):
    episodic_returns = np.asarray(eval_results['episodic_returns'], dtype=np.float64)
    if episodic_returns.size == 0:
        raise ValueError('evaluate_agent returned no episodic returns')
    summary = {
        'mean_eval_return': float(np.mean(episodic_returns)),
        'std_eval_return': float(
            np.std(episodic_returns, ddof=1) if episodic_returns.size > 1 else 0.0
        ),
        'min_eval_return': float(np.min(episodic_returns)),
        'max_eval_return': float(np.max(episodic_returns)),
    }
    if 'successes' in eval_results:
        successes = np.asarray(eval_results['successes'], dtype=np.float64)
        if successes.size:
            summary['mean_eval_success'] = float(np.mean(successes))
            summary['std_eval_success'] = float(
                np.std(successes, ddof=1) if successes.size > 1 else 0.0
            )
    if 'episode_steps' in eval_results:
        episode_steps = np.asarray(eval_results['episode_steps'])
        if episode_steps.size:
            summary['mean_eval_steps'] = float(np.mean(episode_steps))
            summary['best_eval_steps'] = int(np.min(episode_steps))
    return summary


def _vector_info_mask_allows(mask, index, num_envs):
    """Return whether a vector-info value is present for one environment."""
    if mask is None:
        return True
    mask_array = np.asarray(mask)
    if mask_array.ndim == 0:
        return bool(mask_array)
    if mask_array.shape[0] != num_envs:
        return True
    return bool(mask_array[index])


def _unbatch_vector_info(value, index, num_envs):
    """Convert Gymnasium's dict-of-arrays vector info into one env's info."""
    if isinstance(value, dict):
        item = {}
        for key, child_value in value.items():
            # Gymnasium stores the presence mask for ``key`` as ``_key``.
            if key.startswith('_') and key[1:] in value:
                continue
            if not _vector_info_mask_allows(
                value.get(f'_{key}'), index, num_envs
            ):
                continue
            item[key] = _unbatch_vector_info(child_value, index, num_envs)
        return item

    if isinstance(value, np.ndarray):
        if value.ndim > 0 and value.shape[0] == num_envs:
            return value[index]
        return value

    if isinstance(value, (list, tuple)) and len(value) == num_envs:
        return value[index]
    return value


def _completed_vector_episode_infos(step_infos, num_envs):
    """Extract completed episode records from old and new Gymnasium formats.

    Gymnasium 1.x can represent ``final_info`` as a recursively vectorised
    dict of NumPy arrays, while older releases commonly returned an object
    array/list containing one dictionary per environment.
    """
    if not isinstance(step_infos, dict) or 'final_info' not in step_infos:
        return []

    final_infos = step_infos['final_info']
    final_info_mask = step_infos.get('_final_info')
    completed = []

    if isinstance(final_infos, dict):
        candidates = (
            _unbatch_vector_info(final_infos, index, num_envs)
            for index in range(num_envs)
            if _vector_info_mask_allows(final_info_mask, index, num_envs)
        )
    else:
        if isinstance(final_infos, np.ndarray):
            candidates = final_infos.reshape(-1)
        elif isinstance(final_infos, (list, tuple)):
            candidates = final_infos
        else:
            candidates = (final_infos,)

        candidates = (
            final_info
            for index, final_info in enumerate(candidates)
            if _vector_info_mask_allows(final_info_mask, index, num_envs)
        )

    for final_info in candidates:
        if not isinstance(final_info, dict):
            continue
        episode = final_info.get('episode')
        if isinstance(episode, dict) and 'r' in episode and 'l' in episode:
            completed.append(final_info)
    return completed


def _current_task_metadata(env, total_num_steps, change_freq):
    if hasattr(env, 'current_task_metadata'):
        return env.current_task_metadata()

    task_id = getattr(env, 'task_counter', None)
    if task_id is None:
        # Environments without a task counter (currently GridWorld) switch
        # inside step(), so an evaluation exactly on a boundary sees the next
        # task already.
        task_id = int(total_num_steps // change_freq) + 1
    task_name = getattr(env, 'base_task_name', f'task_{task_id}')
    return {'task_id': int(task_id), 'task_name': str(task_name)}




def main():
    from pion_init_options import PION_INITIALIZATIONS, canonicalize_pion_initialization
    from pion_optimizer import PION_UPDATE_MODES, PION_GRAD_PREPROCESS, PION_NORM_MODES, PION_SPECTRUM_MODES

    parser = argparse.ArgumentParser(description='Run RL experiments')
    parser.add_argument('--test_run', action='store_true', help='Run a test run with only 10k steps and eval/save every 2k steps')
    parser.add_argument('--cpu_trial_steps', type=int, default=None,
                        help='Bounded MetaWorld CPU throughput trial (2048..100000 steps); keeps training hyperparameters')
    parser.add_argument('--wandb', action='store_true', help='Log metrics to Weights & Biases (offline mode by default)')
    parser.add_argument('--wandb_online', action='store_true', help='Use online W&B syncing (requires wandb login)')

    # General experiment arguments
    parser.add_argument('--algorithm', type=str, default='parseval', help='Learning algorithm to run for the experiment')
    parser.add_argument('--base_algorithm', type=str, default='ppo_agent', help='Base algorithm for the agent')
    parser.add_argument('--repeat_idx', type=int, default=0, help='Index of the repeat (for multiple runs)')
    parser.add_argument('--env', type=str, default='metaworld_sequence_set2', help='Environment to run')
    parser.add_argument('--change_freq', type=int, default=1e6, help='Frequency to change tasks in the environment')  # note this is overriden below per environment
    parser.add_argument('--num_steps', type=int, default=10000, help='Num steps to run' )  # note this is overriden below per-enviornment
    parser.add_argument('--seed', type=int, default=1,
                        help='Base random seed; repeat_idx is added to it')
    parser.add_argument('--gpu_id', type=int, choices=range(8), default=0,
                        help='CUDA device ID to use (0-7)')
    parser.add_argument(
        '--device',
        choices=('auto', 'cpu', 'cuda'),
        default='auto',
        help='Execution device; auto selects CUDA when available',
    )
    parser.add_argument('--save_path', type=str, default='results/', help='Path to the folder to be saved in')
    parser.add_argument(
        '--experiment_id',
        type=str,
        default=None,
        help='Optional filesystem-safe configuration ID used in result filenames',
    )
    parser.add_argument(
        '--experiment_label',
        type=str,
        default=None,
        help='Optional human-readable configuration label stored with the results',
    )
    parser.add_argument(
        '--sweep_parameter',
        type=str,
        default='',
        help='Name of the method-specific hyperparameter varied by a sweep',
    )
    parser.add_argument(
        '--sweep_value',
        type=float,
        default=None,
        help='Numeric value of the method-specific sweep hyperparameter',
    )
    parser.add_argument('--save_freq', type=int, default=25000, help='Number steps between recording metrics')
    parser.add_argument('--plasticity_interval', type=int, default=25000,
                        help='MetaWorld diagnostic interval in training steps; 0 disables it')
    parser.add_argument('--plasticity_samples', type=int, default=1024,
                        help='Maximum policy inputs per MetaWorld diagnostic probe')
    parser.add_argument('--plasticity_dormant_threshold', type=float, default=0.01)
    parser.add_argument('--plasticity_saturation_threshold', type=float, default=0.99)
    parser.add_argument('--plasticity_rank_rtol', type=float, default=1e-6)
    parser.add_argument('--plasticity_rank_atol', type=float, default=0.0)
    parser.add_argument('--log_interval_seconds', type=float, default=60.0,
                        help='Wall-clock seconds between console progress updates; does not change metric saving or evaluation')
    parser.add_argument('--eval_freq', type=int, default=None,
                        help='Steps between periodic evaluations; 0 disables them (task-end evaluation still runs)')
    parser.add_argument('--task_eval_episodes', type=int, default=10,
                        help='Episodes used for an explicit task-end evaluation')
    parser.add_argument('--save_model_freq', type=int, default=-1, help='Number of steps between saving the model. Set to -1 for never. ')

    # Continual Procgen protocol from C-CHAIN
    parser.add_argument('--procgen_env_name', type=str, default='starpilot',
                        help='Procgen game name (also selectable with --env procgen_<game>)')
    parser.add_argument('--procgen_start_level', type=int, default=20,
                        help='First fixed Procgen level seed')
    parser.add_argument('--procgen_num_levels', type=int, default=5,
                        help='Number of consecutive fixed Procgen levels')
    parser.add_argument('--procgen_level_steps', type=int, default=2_000_000,
                        help='Training steps per Procgen level')
    parser.add_argument('--procgen_distribution_mode', type=str, default='hard',
                        choices=('easy', 'hard', 'extreme', 'memory', 'exploration'),
                        help='Procgen distribution mode')
    parser.add_argument('--procgen_reward_gamma', type=float, default=0.99,
                        help='Discount used by Procgen reward normalization')
    parser.add_argument('--procgen_reward_norm_reset_period', type=int, default=1000,
                        help='Reset period for Procgen discounted-return normalization')

    # Continual Atari mode sequence from FAME
    parser.add_argument('--atari_game', type=str, default='freeway',
                        help='Atari game: freeway or spaceinvaders')
    parser.add_argument('--atari_start_mode', type=int, default=0,
                        help='First ALE mode in the continual sequence')
    parser.add_argument('--atari_num_tasks', type=int, default=None,
                        help='Number of consecutive modes (default: all remaining FAME modes)')
    parser.add_argument('--atari_task_steps', type=int, default=1_000_000,
                        help='Requested transitions per Atari mode; rounded down to full PPO batches')
    parser.add_argument('--atari_num_envs', type=int, default=8,
                        help='Number of synchronous Atari environments')
    parser.add_argument('--atari_base_frameskip', type=int, default=4,
                        help='ALE-v5 internal frameskip (FAME-compatible default: 4)')
    parser.add_argument('--atari_frame_skip', type=int, default=4,
                        help='Outer max-and-skip count used by FAME')
    parser.add_argument('--atari_noop_max', type=int, default=30,
                        help='Maximum no-op reset actions used during training')
    parser.add_argument('--atari_eval_max_steps', type=int, default=1000,
                        help='Maximum agent steps allowed per Atari evaluation episode')
    

    # Arguments for PPO. The internal RPO path is retained only for checkpoint
    # and command-line compatibility; experiments launched here are PPO-only.
    parser.add_argument('--learning_rate', type=float, default=0.0003, help='Learning rate')
    parser.add_argument('--num_envs', type=int, default=1, help='Number of environments')
    parser.add_argument('--rollout_num_steps', type=int, default=2048, help='Number of steps per rollout')
    parser.add_argument('--gamma', type=float, default=0.99, help='Discount factor (gamma)')
    parser.add_argument('--gae_lambda', type=float, default=0.95, help='GAE lambda')
    parser.add_argument('--num_minibatches', type=int, default=32, help='Number of minibatches')
    parser.add_argument('--update_epochs', type=int, default=10, help='Number of epochs per update')
    parser.add_argument('--minibatch_size', type=int, default=64, help='Size of each minibatch')
    parser.add_argument('--norm_adv', type=_parse_bool, default=True, help='Normalize advantages')
    parser.add_argument('--clip_coef', type=float, default=0.2, help='Clip coefficient')
    parser.add_argument('--clip_vloss', type=_parse_bool, default=True, help='Clip value loss')
    parser.add_argument('--ent_coef', type=float, default=0.0, help='Entropy coefficient')
    parser.add_argument('--vf_coef', type=float, default=0.5, help='Value function coefficient')
    parser.add_argument('--max_grad_norm', type=float, default=0.5, help='Maximum gradient norm')
    parser.add_argument(
        '--target_kl', type=float, default=None,
        help='Optional PPO early-stop KL threshold; disabled by default',
    )
    parser.add_argument(
        '--anneal_lr', action=argparse.BooleanOptionalAction, default=None,
        help='Linearly anneal PPO learning rate within each task',
    )
    parser.add_argument('--rpo_alpha', type=float, default=0.0,
                        help='Compatibility option; must be 0 because all experiments use PPO')

    # Parseval regularization
    parser.add_argument('--parseval_reg', type=float, default=None, help='Parseval regularization coefficient')

    # Dynamical isometry and spectral regularization
    parser.add_argument('--iso_reg', type=float, default=None,
                        help='Dynamical-isometry regularization coefficient (paper default: 1e-3)')
    parser.add_argument('--spectral_reg', type=float, default=None,
                        help='Spectral regularization coefficient (local PPO preset: 0.01)')
    parser.add_argument('--spectral_reg_k', type=int, default=2,
                        help='Supported paper experiment exponent k: 2')
    parser.add_argument('--spectral_reg_power_iterations', type=int, default=1,
                        help='Supported persistent normalized power iterations per loss: 1')
    parser.add_argument('--init_spectrum_reg', type=float, default=None,
                        help='Init-spectrum regularization: anchor svdvals(W) to the initial svdvals(W_0)')

    # Pion ablation: orthogonal transformations plus consistent update only.
    parser.add_argument('--pion_exponential', choices=('taylor2', 'taylor4', 'exact', 'cayley', 'polar_express'), default='taylor2',
                        help='Pion map: degree-2 Taylor (default), degree-4 Taylor, matrix exponential, half-step Cayley, or Polar Express polar retraction')
    parser.add_argument('--pion_rms_constant', type=float, default=0.2,
                        help='Pion target first-order update RMS divided by learning rate')
    parser.add_argument('--pion_init', type=canonicalize_pion_initialization,
                        choices=PION_INITIALIZATIONS, default='benchmark',
                        help='Initialization of Pion hidden weights only; benchmark keeps existing initialization; identity sets the flattened matrix diagonal to the gain; uniform_spectrum is a legacy alias for orthogonal')
    parser.add_argument('--pion_init_gain', type=float, default=None,
                        help='Gain for non-benchmark Pion initialization; overrides init_gain. Orthogonal and Identity candidates use 1 or 1.4142135623730951 (sqrt(2)).')
    parser.add_argument('--pion_init_std', type=float, default=0.02,
                        help='Base standard deviation for gaussian Pion initialization, multiplied by its gain')
    parser.add_argument('--pion_mode', choices=PION_UPDATE_MODES, default='bilateral',
                        help='Pion update mode: bilateral (default, both sides every step), '
                             'left_only, right_only, alternate (even steps left / odd steps right), '
                             'or bilateral_no_norm (both sides every step with a fixed step, no '
                             'scale-consistent RMS normalization)')
    parser.add_argument('--pion_grad_preprocess', choices=PION_GRAD_PREPROCESS, default='none',
                        help='Gradient preprocessing fed into the Pion rotation: none (raw gradient), '
                             'adam (bias-corrected m_hat/sqrt(v_hat) momentum), or muon (SVD '
                             'orthogonalization to U V^T)')
    parser.add_argument('--pion_norm_mode', choices=PION_NORM_MODES, default='absolute',
                        help='Pion normalization target: absolute (default, per-element RMS via '
                             'rms_constant) or relative (HP-Pion, relative update via rho and the '
                             'initial weight norm)')
    parser.add_argument('--pion_rho', type=float, default=1.0,
                        help='Relative update scale for Pion relative norm (HP-Pion); ignored for absolute')
    parser.add_argument('--pion_spectrum_mode', choices=PION_SPECTRUM_MODES, default='fixed',
                        help='Pion learnable-spectrum mode (BCD-Pion Block 3): fixed (no spectrum update, default), '
                             'learnable (per-Ks-step SVD spectrum update g_s=diag(U^T G V) + clip to '
                             '[pion_sigma_min, pion_sigma_max]), or learnable_noclip (spectrum update, no clip). '
                             'Mutually exclusive with --pion_spectral_clip_alpha.')
    parser.add_argument('--pion_sigma_min', type=float, default=0.0,
                        help='Global lower spectral bound for learnable spectrum (absolute; orthogonal init has unit '
                             'singular values, so this equals sigma_min/sigma_init)')
    parser.add_argument('--pion_sigma_max', type=float, default=1.0,
                        help='Global upper spectral bound for learnable spectrum')
    parser.add_argument('--pion_spectral_clip_alpha', type=float, default=0.0,
                        help='Allowable relative deviation of each singular value from its initial value for '
                             'Pion spectral clipping (0 disables). Singular values are clamped to '
                             '[(1-alpha)*lambda_init, (1+alpha)*lambda_init] every pion_spectral_clip_every steps.')
    parser.add_argument('--pion_spectral_clip_every', type=int, default=50000,
                        help='Period (in optimizer steps) between two Pion spectral-clipping projections.')
    parser.add_argument('--pion_head_lr', type=float, default=None,
                        help='LR for Pion input/output heads (and biases); defaults to --learning_rate.')
    parser.add_argument('--pion_clip_lr', type=float, default=None,
                        help='LR for the Pion spectral-clipping gradient step; defaults to --learning_rate.')

    # BCD-Pion: block-orthogonal coupling (Block 4) + learnable spectrum (Block 3), explicit factorization.
    parser.add_argument('--bcd_mode', choices=('bilateral', 'alternate', 'left_only', 'right_only'), default='alternate',
                        help='BCD-Pion rotation mode: alternate (default, odd/even), bilateral, left_only, right_only')
    parser.add_argument('--bcd_couple', type=_parse_bool, default=True,
                        help='Enable block coupling (Block 4) on the output-side direction matrix')
    parser.add_argument('--bcd_sigma_min', type=float, default=0.1,
                        help='Global lower spectral bound (absolute; orthogonal init has unit singular values)')
    parser.add_argument('--bcd_sigma_max', type=float, default=4.0,
                        help='Global upper spectral bound (absolute)')
    parser.add_argument('--bcd_spectrum_lr', type=float, default=None,
                        help='Spectrum learning rate eta_s; defaults to --learning_rate.')
    parser.add_argument('--bcd_spectrum_every', type=int, default=5,
                        help='Spectrum update period K_s (optimizer steps)')
    parser.add_argument('--bcd_rho_max', type=float, default=0.7,
                        help='Coupling spectral-norm upper bound rho_max < 1')
    parser.add_argument('--bcd_couple_lr', type=float, default=None,
                        help='Coupling learning rate eta_R; defaults to --learning_rate.')
    parser.add_argument('--bcd_couple_every', type=int, default=5,
                        help='Coupling update period K_R (optimizer steps)')

    # Full persistent bilateral Cayley reparameterization, with benchmark Adam.
    parser.add_argument('--cayley_learning_rate', type=float, default=None,
                        help='Optional initial LR for Cayley coordinates; defaults to the benchmark learning_rate. The optimizer remains benchmark Adam.')
    parser.add_argument('--cayley_init', type=canonicalize_pion_initialization,
                        choices=PION_INITIALIZATIONS, default='benchmark',
                        help='Frozen hidden W0 initialization for Cayley; same candidates as pion_init, default benchmark.')
    parser.add_argument('--cayley_init_gain', type=float, default=None,
                        help='Gain for non-benchmark Cayley W0 initialization; overrides init_gain.')
    parser.add_argument('--cayley_init_std', type=float, default=0.02,
                        help='Base Gaussian standard deviation for Cayley W0 initialization.')

    # Adding additional learnable parameters
    parser.add_argument('--input_scale', type=float, default=1, help='Input scaling factor')
    parser.add_argument('--learnable_input_scale', type=_parse_bool, default=False, help='Make input scale learnable')
    parser.add_argument('--add_diag_layer', type=_parse_bool, default=None,
                        help='Add diagonal layers; MetaWorld Parseval defaults to True, and explicit False disables them')

    # Other loss of plasticity methods
    parser.add_argument('--layer_norm', type=_parse_bool, default=False, help='Use layer normalization')
    parser.add_argument('--layer_norm_no_params', type=_parse_bool, default=False, help='Layer norm without additional parameters')
    parser.add_argument('--weight_decay', type=float, default=None, help='Weight decay coefficient')
    parser.add_argument('--tuned_adam', type=_parse_bool, default=False, help='Use tuned Adam optimizer')
    parser.add_argument('--adam_rms', type=_parse_bool, default=False, help='Use Adam with per-hidden-weight update RMS normalization (constant update RMS)')
    parser.add_argument('--adam_rms_constant', type=float, default=0.2, help='Target update RMS divided by learning rate for Adam RMS')
    parser.add_argument('--hyperball', type=_parse_bool, default=False, help='Use Hyperball optimizer (fixed weight Frobenius norm, unit-normalized updates)')
    # Node-recycling plasticity interventions
    parser.add_argument('--cbp_replacement_rate', type=float, default=None,
                        help='CBP fraction of hidden features replaced per optimizer step')
    parser.add_argument('--cbp_maturity_threshold', type=int, default=1000,
                        help='CBP minimum hidden-feature age in optimizer steps')
    parser.add_argument('--cbp_decay_rate', type=float, default=0.99,
                        help='Author RL GnT contribution utility EMA decay rate')
    parser.add_argument('--redo_threshold', type=float, default=None,
                        help='ReDo normalized dormancy threshold (local PPO default: 0.01; official RL recycler adaptation)')
    parser.add_argument('--redo_period', type=int, default=None,
                        help='PPO optimization epochs between ReDo applications (default: 10 for MetaWorld, 1 otherwise)')
    parser.add_argument('--intervention_samples', type=int, default=512,
                        help='Maximum fresh ReDo rollout observations; CBP uses the full optimizer minibatch')
    # Perturb (for Shrink-and-Perturb, combine with weight decay)
    parser.add_argument('--perturb', type=float, default=None, help='Perturbation factor')
    parser.add_argument('--perturb_dist', type=str, default='xavier',
                        help='Distribution for perturbations (e.g., xavier)')
    # Regenerative regularization
    parser.add_argument('--regen', type=float, default=None, help='Regeneration factor')
    parser.add_argument('--regen_wasserstein', type=_parse_bool, default=False, help='Use Wasserstein loss for regeneration')

    # Network architecture arguments
    parser.add_argument('--network_type', type=str, default='mlp', choices=('mlp', 'impala', 'atari'),
                        help='Policy/value network architecture (benchmarks select their CNN)')
    parser.add_argument('--weight_init', type=str, default='orthogonal', help='Weight initialization method')
    parser.add_argument('--net_width', type=int, default=64, help='Width of the network layers')
    parser.add_argument('--net_activation', type=str, default='tanh', help='Hidden activation: MetaWorld locks tanh; Procgen and Atari lock relu, for every algorithm')
    parser.add_argument('--init_gain', type=float, default=None, help='Gain for weight initialization (if applicable)')

    # Ablations
    parser.add_argument('--parseval_norm', type=_parse_bool, default=False, help='Normalize row weight vectors before applying Parseval reg')
    parser.add_argument('--parseval_last_layer', type=_parse_bool, default=False,
                        help='Compatibility flag; True is unsupported because Parseval regularizes hidden layers only')
    parser.add_argument('--parseval_num_groups', type=int, default=1, help='Number of groups for Parseval regularization')


    args = parser.parse_args()
    args.algorithm = args.algorithm.lower()
    args.cayley_init = canonicalize_pion_initialization(args.cayley_init)
    # Store the canonical name even when arguments are supplied programmatically.
    args.pion_init = canonicalize_pion_initialization(args.pion_init)
    learning_rate_was_explicit = any(
        token == '--learning_rate' or token.startswith('--learning_rate=')
        for token in sys.argv[1:]
    )
    save_freq_was_explicit = any(
        token == '--save_freq' or token.startswith('--save_freq=')
        for token in sys.argv[1:]
    )

    if args.rpo_alpha != 0.0:
        parser.error(
            '--rpo_alpha must be 0: parseval_reg-main is configured to use PPO '
            'for every environment and algorithm'
        )

    if args.parseval_last_layer:
        parser.error(
            '--parseval_last_layer True is unsupported: Parseval regularization '
            'applies to hidden layers only'
        )

    valid_algorithms = {
        'base', 'vanilla', 'parseval', 'iso', 'dynamical_isometry',
        'spectral', 'spectral_reg',
        'snp',
        'cbp', 'continual_backprop',
        'redo', 're_do',
        'layer_norm', 'regen', 'w-regen', 'pion', 'cayley', 'bcdpion'
    }
    if args.algorithm not in valid_algorithms:
        raise ValueError(
            f"Unknown algorithm '{args.algorithm}'. Choose one of {sorted(valid_algorithms)}"
        )
    
    # Set different defaults depending on the env and algorithm
    if "atari" in args.env.lower():
        if args.env.lower().startswith('atari_'):
            args.atari_game = args.env.lower()[len('atari_'):]
        normalized_game = args.atari_game.lower().replace('_', '').replace('-', '')
        game_aliases = {
            'freeway': 'freeway',
            'spaceinvaders': 'spaceinvaders',
        }
        if normalized_game not in game_aliases:
            parser.error('--atari_game must be freeway or spaceinvaders')
        args.atari_game = game_aliases[normalized_game]
        fame_modes = {
            'freeway': tuple(range(8)),
            'spaceinvaders': tuple(range(10)),
        }[args.atari_game]
        if args.atari_start_mode not in fame_modes:
            parser.error(
                f'--atari_start_mode {args.atari_start_mode} is outside the '
                f'FAME {args.atari_game} modes {fame_modes}'
            )
        remaining_tasks = len(fame_modes) - fame_modes.index(args.atari_start_mode)
        if args.atari_num_tasks is None:
            args.atari_num_tasks = remaining_tasks
        if args.atari_num_tasks <= 0 or args.atari_num_tasks > remaining_tasks:
            parser.error(
                f'--atari_num_tasks must be in [1, {remaining_tasks}] for '
                f'start mode {args.atari_start_mode}'
            )
        if args.atari_num_envs <= 0:
            parser.error('--atari_num_envs must be positive')
        if args.atari_task_steps <= 0:
            parser.error('--atari_task_steps must be positive')
        if args.atari_eval_max_steps <= 0:
            parser.error('--atari_eval_max_steps must be positive')
        if args.parseval_num_groups > 1:
            parser.error(
                '--parseval_num_groups > 1 is not supported for Atari: the '
                'Nature CNN has heterogeneous convolution/hidden widths'
            )

        # Honor an explicit Cayley base LR while preserving legacy Atari presets.
        if args.algorithm != 'cayley' or not learning_rate_was_explicit:
            args.learning_rate = 2.5e-4
        args.num_envs = args.atari_num_envs
        args.rollout_num_steps = 128
        args.num_minibatches = 4
        # None makes PPO_Agent derive 1024 / 4 = 256 without changing the
        # requested 128 vector steps per rollout.
        args.minibatch_size = None
        args.update_epochs = 4
        args.gamma = 0.99
        args.gae_lambda = 0.95
        args.norm_adv = True
        args.clip_coef = 0.1
        args.clip_vloss = True
        args.ent_coef = 0.01
        args.vf_coef = 0.5
        args.max_grad_norm = 0.5
        args.rpo_alpha = 0
        args.network_type = 'atari'
        args.weight_init = 'orthogonal'
        args.net_width = 64
        args.init_gain = None
        if args.anneal_lr is None:
            args.anneal_lr = True

        batch_size = args.num_envs * args.rollout_num_steps
        args.atari_effective_task_steps = (
            args.atari_task_steps // batch_size
        ) * batch_size
        if args.atari_effective_task_steps <= 0:
            parser.error(
                f'--atari_task_steps must be at least one PPO batch '
                f'({batch_size} transitions)'
            )
        args.change_freq = args.atari_effective_task_steps
        args.num_steps = args.change_freq * args.atari_num_tasks
        if not save_freq_was_explicit:
            args.save_freq = 10_000
        if args.eval_freq is None:
            args.eval_freq = 0

        if args.algorithm in ('base', 'vanilla'):
            ...
        elif args.algorithm == 'parseval':
            if args.parseval_reg is None:
                args.parseval_reg = 0.001
        elif args.algorithm in ('iso', 'dynamical_isometry'):
            if args.iso_reg is None:
                args.iso_reg = 0.001
        elif args.algorithm in ('spectral', 'spectral_reg'):
            if args.spectral_reg is None:
                args.spectral_reg = 0.01
        elif args.algorithm == 'snp':
            if args.perturb is None:
                args.perturb = 0.001
            if args.weight_decay is None:
                args.weight_decay = 0.001
        elif args.algorithm == 'layer_norm':
            # Kept for CLI compatibility, although the requested Atari suite
            # does not include this method.
            args.layer_norm = True
        elif args.algorithm == 'regen':
            if args.regen is None:
                args.regen = 0.001
        elif args.algorithm == 'w-regen':
            if args.regen is None:
                args.regen = 0.001
            args.regen_wasserstein = True

    elif "procgen" in args.env.lower():
        args.change_freq = args.procgen_level_steps
        args.num_steps = args.procgen_level_steps * args.procgen_num_levels
        args.save_freq = 10_000
        if args.eval_freq is None:
            # C-CHAIN reports online episode statistics during training. Keep
            # expensive isolated evaluation for the task boundaries.
            args.eval_freq = 0

        args.learning_rate = 0.001
        args.num_envs = 1
        args.rollout_num_steps = 1000
        args.num_minibatches = 8
        args.minibatch_size = 125
        args.update_epochs = 3
        args.gamma = 0.999
        args.gae_lambda = 0.95
        args.ent_coef = 0.01
        args.rpo_alpha = 0
        args.network_type = 'impala'
        args.net_width = 256
        args.weight_init = 'xavier'
        args.init_gain = 1.0

        if args.algorithm in ('base', 'vanilla'):
            ...
        elif args.algorithm == 'parseval':
            if args.parseval_reg is None:
                args.parseval_reg = 0.001
        elif args.algorithm in ('iso', 'dynamical_isometry'):
            if args.iso_reg is None:
                args.iso_reg = 0.001
        elif args.algorithm in ('spectral', 'spectral_reg'):
            if args.spectral_reg is None:
                args.spectral_reg = 0.01
        elif args.algorithm == 'snp':
            if args.perturb is None:
                args.perturb = 0.001
            if args.weight_decay is None:
                args.weight_decay = 0.001
        elif args.algorithm == 'layer_norm':
            args.layer_norm = True
        elif args.algorithm == 'regen':
            if args.regen is None:
                args.regen = 0.001
        elif args.algorithm == 'w-regen':
            if args.regen is None:
                args.regen = 0.001
            args.regen_wasserstein = True

    elif "gridworld" in args.env: 
        args.change_freq = 40000
        args.num_steps = 800000
        args.save_freq = 5000

        args.learning_rate = 0.00025  
        args.rollout_num_steps = 128  
        args.num_minibatches = 4  
        args.update_epochs = 4 
        args.minibatch_size = 32  
        args.ent_coef = 0.01 
        args.rpo_alpha = 0  

        if args.algorithm in ('base', 'vanilla'):
            ...
        elif args.algorithm == 'parseval':
            if args.parseval_reg is None:
                args.parseval_reg = 0.001

        elif args.algorithm in ('iso', 'dynamical_isometry'):
            if args.iso_reg is None:
                args.iso_reg = 0.001

        elif args.algorithm in ('spectral', 'spectral_reg'):
            if args.spectral_reg is None:
                args.spectral_reg = 0.01

        elif args.algorithm == 'snp':  # shrink and perturb
            if args.perturb is None:
                args.perturb = 0.001
            if args.weight_decay is None:
                args.weight_decay = 0.001

        elif args.algorithm == 'layer_norm':  # layer normalization
            args.layer_norm = True
            
        elif args.algorithm == 'regen':  # regenerative regularization (l2-init)
            if args.regen is None:
                args.regen = 0.001
            
        elif args.algorithm == 'w-regen':  # wasserstein version
            if args.regen is None:
                args.regen = 0.001
            args.regen_wasserstein = True

    elif "lunarlander" in args.env: 
        args.num_steps = 1e7
        args.change_freq = 500000

        args.rollout_num_steps = 128  
        args.num_minibatches = 4  
        args.update_epochs = 4 
        args.minibatch_size = 32  
        args.ent_coef = 0.0001 
        args.rpo_alpha = 0  

        if args.algorithm in ('base', 'vanilla'):
            ...
        elif args.algorithm == 'parseval':
            if args.parseval_reg is None:
                args.parseval_reg = 0.0001

        elif args.algorithm in ('iso', 'dynamical_isometry'):
            if args.iso_reg is None:
                args.iso_reg = 0.001

        elif args.algorithm in ('spectral', 'spectral_reg'):
            if args.spectral_reg is None:
                args.spectral_reg = 0.01

        elif args.algorithm == 'snp':  # shrink and perturb
            if args.perturb is None:
                args.perturb = 0.001
            if args.weight_decay is None:
                args.weight_decay = 0.001

        elif args.algorithm == 'layer_norm':  # layer normalization
            args.layer_norm = True
            
        elif args.algorithm == 'regen':  # regenerative regularization (l2-init)
            if args.regen is None:
                args.regen = 0.001
            
        elif args.algorithm == 'w-regen':  # wasserstein version
            if args.regen is None:
                args.regen = 0.001
            args.regen_wasserstein = True

    elif "quadruped" in args.env: 
        args.num_steps = 12000000
        args.change_freq = 1500000

        args.entropy_coef = 0.0001
        args.learnable_input_scale = True

        if args.algorithm in ('base', 'vanilla'):
            ...
        elif args.algorithm == 'parseval':
            if args.parseval_reg is None:
                args.parseval_reg = 0.0001

        elif args.algorithm in ('iso', 'dynamical_isometry'):
            if args.iso_reg is None:
                args.iso_reg = 0.001

        elif args.algorithm in ('spectral', 'spectral_reg'):
            if args.spectral_reg is None:
                args.spectral_reg = 0.01

        elif args.algorithm == 'snp':  # shrink and perturb
            if args.perturb is None:
                args.perturb = 0.001
            if args.weight_decay is None:
                args.weight_decay = 0.001

        elif args.algorithm == 'layer_norm':  # layer normalization
            args.layer_norm = True
            
        elif args.algorithm == 'regen':  # regenerative regularization (l2-init)
            if args.regen is None:
                args.regen = 0.01
            
        elif args.algorithm == 'w-regen':  # wasserstein version
            if args.regen is None:
                args.regen = 0.001
            args.regen_wasserstein = True


    elif "metaworld" in args.env: 
        args.num_steps = 1e7
        args.change_freq = 1e6

        if args.algorithm in ('base', 'vanilla'):
            ...
        elif args.algorithm == 'parseval':
            if args.parseval_reg is None:
                args.parseval_reg = 0.001
            if args.add_diag_layer is None:
                args.add_diag_layer = True

        elif args.algorithm in ('iso', 'dynamical_isometry'):
            if args.iso_reg is None:
                args.iso_reg = 0.001

        elif args.algorithm in ('spectral', 'spectral_reg'):
            if args.spectral_reg is None:
                args.spectral_reg = 0.01

        elif args.algorithm == 'snp':  # shrink and perturb
            if args.perturb is None:
                args.perturb = 0.001
            if args.weight_decay is None:
                args.weight_decay = 0.001

        elif args.algorithm == 'layer_norm':  # layer normalization
            args.layer_norm = True
            
        elif args.algorithm == 'regen':  # regenerative regularization (l2-init)
            if args.regen is None:
                args.regen = 0.01
            
        elif args.algorithm == 'w-regen':  # wasserstein version
            if args.regen is None:
                args.regen = 0.001
            args.regen_wasserstein = True

    else:
        raise AssertionError("Invalid env", args.env)

    if args.anneal_lr is None:
        args.anneal_lr = False
    if args.add_diag_layer is None:
        args.add_diag_layer = False

    _resolve_activation_and_intervention_defaults(args, parser)

    if args.parseval_reg is None:
        args.parseval_reg = 0.0
    if args.iso_reg is None:
        args.iso_reg = 0.0
    if args.spectral_reg is None:
        args.spectral_reg = 0.0
    if args.init_spectrum_reg is None:
        args.init_spectrum_reg = 0.0
    if args.weight_decay is None:
        args.weight_decay = 0.0
    if args.perturb is None:
        args.perturb = 0.0
    if args.regen is None:
        args.regen = 0.0
    if args.algorithm in ('cbp', 'continual_backprop') and args.cbp_replacement_rate is None:
        args.cbp_replacement_rate = 1e-5
    if args.algorithm in ('redo', 're_do') and args.redo_threshold is None:
        args.redo_threshold = 0.01
    if args.cbp_replacement_rate is None:
        args.cbp_replacement_rate = 0.0

    args.pion = args.algorithm == 'pion'
    args.cayley = args.algorithm == 'cayley'
    args.bcd_pion = args.algorithm == 'bcdpion'
    if args.cayley_learning_rate is not None:
        if not args.cayley:
            parser.error('--cayley_learning_rate requires --algorithm cayley')
        if not 0 < args.cayley_learning_rate < float('inf'):
            parser.error('--cayley_learning_rate must be finite and positive')
    if args.cayley:
        if not 0 < args.learning_rate < float('inf'):
            parser.error('--learning_rate must be finite and positive')
        if args.cayley_init == 'benchmark' and args.cayley_init_gain is not None:
            parser.error('--cayley_init_gain requires a non-benchmark --cayley_init')
        if args.cayley_init != 'benchmark':
            cayley_gain = (args.cayley_init_gain if args.cayley_init_gain is not None else
                           (args.init_gain if args.init_gain is not None else 1.0))
            if not 0 < cayley_gain < float('inf'):
                parser.error('Cayley initialization gain must be finite and positive')
            if args.cayley_init == 'gaussian':
                if not 0 < args.cayley_init_std < float('inf'):
                    parser.error('--cayley_init_std must be finite and positive')
                if not 0 < args.cayley_init_std * cayley_gain < float('inf'):
                    parser.error('Cayley effective Gaussian standard deviation must be finite and positive')
        if (args.pion_init != 'benchmark' or args.pion_init_gain is not None
                or args.pion_init_std != 0.02 or args.pion_exponential != 'taylor2'
                or args.pion_rms_constant != 0.2 or args.pion_mode != 'bilateral'):
            parser.error('Use --cayley_init options for Cayley; Pion update options do not apply')
    elif (args.cayley_init != 'benchmark' or args.cayley_init_gain is not None
          or args.cayley_init_std != 0.02):
        parser.error('--cayley_init options require --algorithm cayley')
    if not 0 < args.pion_rms_constant < float('inf'):
        parser.error('--pion_rms_constant must be finite and positive')
    if args.bcd_pion:
        if args.bcd_couple and args.net_width % 2 != 0:
            parser.error('--bcd_couple requires an even net_width (hidden rank must be even)')
        if not 0 <= args.bcd_sigma_min < args.bcd_sigma_max:
            parser.error('--bcd_sigma_min/--bcd_sigma_max must satisfy 0 <= sigma_min < sigma_max')
        if not 0 < args.bcd_rho_max < 1:
            parser.error('--bcd_rho_max must satisfy 0 < rho_max < 1')
        if args.bcd_spectrum_lr is not None and not 0 < args.bcd_spectrum_lr < float('inf'):
            parser.error('--bcd_spectrum_lr must be finite and positive')
        if args.bcd_couple_lr is not None and not 0 < args.bcd_couple_lr < float('inf'):
            parser.error('--bcd_couple_lr must be finite and positive')
    if args.pion:
        if args.pion_init == 'benchmark' and args.pion_init_gain is not None:
            parser.error('--pion_init_gain requires a non-benchmark --pion_init')
        if args.pion_init != 'benchmark':
            pion_initial_gain = (args.pion_init_gain if args.pion_init_gain is not None else
                                 (args.init_gain if args.init_gain is not None else 1.0))
            if not 0 < pion_initial_gain < float('inf'):
                parser.error('Pion initialization gain must be finite and positive')
            if args.pion_init == 'gaussian':
                if not 0 < args.pion_init_std < float('inf'):
                    parser.error('--pion_init_std must be finite and positive')
                if not 0 < args.pion_init_std * pion_initial_gain < float('inf'):
                    parser.error('Pion effective Gaussian standard deviation must be finite and positive')
        if args.pion_mode != 'bilateral' and args.pion_exponential != 'taylor2':
            parser.error('--pion_mode one-sided, alternate and no-norm modes require --pion_exponential taylor2')
        if args.pion_head_lr is not None and not 0 < args.pion_head_lr < float('inf'):
            parser.error('--pion_head_lr must be finite and positive')
        if args.pion_clip_lr is not None and not 0 < args.pion_clip_lr < float('inf'):
            parser.error('--pion_clip_lr must be finite and positive')
        if args.pion_spectrum_mode != 'fixed' and args.pion_spectral_clip_alpha > 0:
            parser.error('--pion_spectrum_mode and --pion_spectral_clip_alpha are mutually exclusive')
        if args.pion_spectrum_mode == 'learnable' and not (0 <= args.pion_sigma_min < args.pion_sigma_max < float('inf')):
            parser.error('--pion_sigma_min/--pion_sigma_max must satisfy 0 <= sigma_min < sigma_max for learnable spectrum')
    if args.pion or args.cayley:
        # Pion 的 adamw 梯度预处理需要 weight_decay（解耦权重衰减）；其余 pion/cayley 仍拒绝。
        weight_decay_conflict = args.weight_decay
        if args.pion and args.pion_grad_preprocess == 'adamw':
            weight_decay_conflict = 0.0
        conflicts = {
            'weight_decay': weight_decay_conflict, 'parseval_reg': args.parseval_reg,
            'iso_reg': args.iso_reg, 'spectral_reg': args.spectral_reg,
            'cbp_replacement_rate': args.cbp_replacement_rate,
            'redo_threshold': args.redo_threshold is not None,
            'perturb': args.perturb, 'regen': args.regen,
            'regen_wasserstein': args.regen_wasserstein,
            'add_diag_layer': args.add_diag_layer,
            'learnable_input_scale': args.learnable_input_scale,
            'layer_norm': args.layer_norm, 'layer_norm_no_params': args.layer_norm_no_params,
            'parseval_norm': args.parseval_norm, 'parseval_last_layer': args.parseval_last_layer,
        }
        enabled = [name for name, value in conflicts.items() if value]
        if enabled:
            method_name = 'Cayley' if args.cayley else 'Pion'
            parser.error(method_name + ' is a standalone method; incompatible options: '
                         + ', '.join('--' + name for name in enabled))


    if args.test_run:
        args.num_steps = 10000
        if 'atari' not in args.env.lower() or not save_freq_was_explicit:
            args.save_freq = 2000
        if 'procgen' in args.env.lower():
            args.change_freq = args.num_steps
            args.procgen_num_levels = 1
        elif 'atari' in args.env.lower():
            # Ten complete 8x128 PPO batches: short, but no rollout straddles
            # a task boundary.
            args.atari_num_tasks = 1
            args.atari_effective_task_steps = (
                args.atari_num_envs * args.rollout_num_steps * 10
            )
            args.change_freq = args.atari_effective_task_steps
            args.num_steps = args.change_freq

    if args.cpu_trial_steps is not None:
        if (args.device != 'cpu' or not args.env.startswith('metaworld_sequence_')
                or args.test_run or not 2048 <= args.cpu_trial_steps <= 100000):
            parser.error('--cpu_trial_steps requires --device cpu, a MetaWorld sequence, '
                         '2048..100000 steps, and no --test_run')
        # Apply after environment defaults so a short trial cannot become a
        # 10-million-step run. Unlike --test_run, keep rollout/eval/save settings.
        args.num_steps = args.cpu_trial_steps

    if args.eval_freq is None:
        args.eval_freq = args.save_freq
    if args.eval_freq < 0:
        raise ValueError('eval_freq must be non-negative')
    if args.task_eval_episodes <= 0:
        raise ValueError('task_eval_episodes must be positive')
    if not 0 < args.log_interval_seconds < float('inf'):
        parser.error('--log_interval_seconds must be finite and positive')
    if 'atari' in args.env.lower():
        _validate_atari_step_frequencies(
            args.save_freq,
            args.eval_freq,
            args.atari_num_envs,
            args.save_model_freq,
        )

    if args.plasticity_interval < 0:
        parser.error('--plasticity_interval must be non-negative')
    if args.plasticity_samples < 2:
        parser.error('--plasticity_samples must be at least 2')
    for name in ('plasticity_dormant_threshold', 'plasticity_rank_rtol', 'plasticity_rank_atol'):
        if not 0 <= getattr(args, name) < float('inf'):
            parser.error(f'--{name} must be finite and non-negative')
    if not 0 < args.plasticity_saturation_threshold <= 1:
        parser.error('--plasticity_saturation_threshold must be in (0, 1]')
    args.plasticity_metrics = 'metaworld' in args.env.lower() and args.plasticity_interval > 0

    # Match C-CHAIN's reproducibility setup and seed every repeat separately.
    run_seed = args.seed + args.repeat_idx
    random.seed(run_seed)
    np.random.seed(run_seed)
    torch.manual_seed(run_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(run_seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    # initialize config
    experiment_id = args.experiment_id or args.algorithm
    if re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', experiment_id) is None:
        parser.error(
            '--experiment_id must start with an alphanumeric character and '
            'contain only letters, digits, underscore, dot, or hyphen'
        )
    experiment_label = args.experiment_label or ('Cayley' if experiment_id == 'cayley' else experiment_id)

    save_env_name = args.env
    if args.env.lower() == 'procgen':
        save_env_name = f'procgen_{args.procgen_env_name}'
    elif args.env.lower() == 'atari':
        save_env_name = f'atari_{args.atari_game}'
    save_tag = f"{save_env_name}_{experiment_id}_{args.repeat_idx}"
    if args.wandb:
        import wandb
        try:
            wandb.init(project="parseval-reg", name=save_tag, config=vars(args),
                       mode="online" if args.wandb_online else "offline")
        except Exception as e:
            # online init 失败（网络/并发超时）时降级 offline，不中断训练
            if args.wandb_online:
                print(f"[wandb] online init failed ({e}), falling back to offline mode")
                wandb.init(project="parseval-reg", name=save_tag, config=vars(args),
                           mode="offline")
            else:
                raise
    config_obj = ConfigDictConverter(vars(args))
    agent_parameters = config_obj.agent_dict
    env_parameters = config_obj.env_dict
    num_steps_per_run = args.num_steps
    save_path = args.save_path

    print(f"Start RL run!")
    print(agent_parameters)
    print(env_parameters)
    cuda_available = torch.cuda.is_available()
    if args.device == 'cuda' and not cuda_available:
        raise RuntimeError('--device cuda was requested, but CUDA is unavailable')

    if args.device != 'cpu' and cuda_available:
        visible_gpu_count = torch.cuda.device_count()
        if args.gpu_id >= visible_gpu_count:
            raise ValueError(
                f"GPU {args.gpu_id} was requested, but only {visible_gpu_count} CUDA device(s) are visible"
            )
        device = torch.device(f"cuda:{args.gpu_id}")
        torch.cuda.set_device(device)
        print(f"Running on GPU {args.gpu_id}: {torch.cuda.get_device_name(device)}")
    else:
        device = torch.device("cpu")
        reason = "requested" if args.device == 'cpu' else "CUDA is unavailable"
        print(f"Running on CPU ({reason})")


    # TODO check this
    # if env_parameters['local_run']:
    #     print("LOCAL RUN")

    start_time = time.perf_counter()

    # initialize logger, agent, env
    metric_logger = RLLogger(args.save_freq, args.save_model_freq)
    metric_logger.reset()  # reset for run
    metric_logger.metrics['run_seed'].append(int(run_seed))
    metric_logger.metrics['repeat_idx'].append(int(args.repeat_idx))
    metric_logger.metrics['algorithm'].append(str(args.algorithm))
    metric_logger.metrics['experiment_id'].append(str(experiment_id))
    metric_logger.metrics['experiment_label'].append(str(experiment_label))
    metric_logger.metrics['sweep_parameter'].append(str(args.sweep_parameter))
    metric_logger.metrics['sweep_value'].append(args.sweep_value)
    resolved_hyperparameters = {
        'parseval_reg': float(args.parseval_reg),
        'parseval_norm': bool(args.parseval_norm),
        'parseval_num_groups': int(args.parseval_num_groups),
        'iso_reg': float(args.iso_reg),
        'spectral_reg': float(args.spectral_reg),
        'spectral_reg_k': int(args.spectral_reg_k),
        'spectral_reg_power_iterations': int(
            args.spectral_reg_power_iterations
        ),
        'init_spectrum_reg': float(args.init_spectrum_reg),
        'perturb': float(args.perturb),
        'perturb_dist': str(args.perturb_dist),
        'weight_decay': float(args.weight_decay),
        'cbp_replacement_rate': float(args.cbp_replacement_rate),
        'cbp_maturity_threshold': int(args.cbp_maturity_threshold),
        'cbp_decay_rate': float(args.cbp_decay_rate),
        'redo_threshold': (
            None if args.redo_threshold is None else float(args.redo_threshold)
        ),
        'redo_period': int(args.redo_period),
        'intervention_implementation': 'author_rl_cbp_and_dopamine_redo_v3',
        'intervention_samples': int(args.intervention_samples),
        'regen': float(args.regen),
        'regen_wasserstein': bool(args.regen_wasserstein),
        'learning_rate': float(args.learning_rate),
        'num_envs': int(args.num_envs),
        'rollout_num_steps': int(args.rollout_num_steps),
        'batch_size': int(args.num_envs * args.rollout_num_steps),
        'num_minibatches': int(args.num_minibatches),
        'minibatch_size': int(
            args.minibatch_size
            if args.minibatch_size is not None
            else args.num_envs * args.rollout_num_steps
            // args.num_minibatches
        ),
        'update_epochs': int(args.update_epochs),
        'gamma': float(args.gamma),
        'gae_lambda': float(args.gae_lambda),
        'norm_adv': bool(args.norm_adv),
        'clip_coef': float(args.clip_coef),
        'clip_vloss': bool(args.clip_vloss),
        'ent_coef': float(args.ent_coef),
        'vf_coef': float(args.vf_coef),
        'max_grad_norm': float(args.max_grad_norm),
        'target_kl': (
            None if args.target_kl is None else float(args.target_kl)
        ),
        'tuned_adam': bool(args.tuned_adam),
        'adam_rms': bool(args.adam_rms),
        'adam_rms_constant': float(args.adam_rms_constant),
        'hyperball': bool(args.hyperball),
        'anneal_lr': bool(args.anneal_lr),
        'network_type': str(args.network_type),
        'model_architecture': (
            'shared_impala_v1'
            if str(args.network_type).lower() == 'impala'
            else (
                'shared_nature_cnn_v1'
                if str(args.network_type).lower() == 'atari'
                else 'separate_mlp_actor_critic'
            )
        ),
        'weight_init': str(args.weight_init),
        'init_gain': None if args.init_gain is None else float(args.init_gain),
        'layer_norm': bool(args.layer_norm),
        'layer_norm_no_params': bool(args.layer_norm_no_params),
        'add_diag_layer': bool(args.add_diag_layer),
        'input_scale': float(args.input_scale),
        'learnable_input_scale': bool(args.learnable_input_scale),
        'rpo_alpha': float(args.rpo_alpha),
        'pion': bool(args.pion),
        'pion_rms_constant': float(args.pion_rms_constant),
        'pion_exponential': str(args.pion_exponential),
        'pion_init': str(args.pion_init),
        'pion_init_gain': args.pion_init_gain,
        'pion_init_std': float(args.pion_init_std),
        'pion_mode': str(args.pion_mode),
        'pion_grad_preprocess': str(args.pion_grad_preprocess),
        'pion_norm_mode': str(args.pion_norm_mode),
        'pion_rho': float(args.pion_rho),
        'pion_spectrum_mode': str(args.pion_spectrum_mode),
        'pion_sigma_min': float(args.pion_sigma_min),
        'pion_sigma_max': float(args.pion_sigma_max),
        'pion_spectral_clip_alpha': float(args.pion_spectral_clip_alpha),
        'pion_spectral_clip_every': int(args.pion_spectral_clip_every),
        'pion_head_lr': None if args.pion_head_lr is None else float(args.pion_head_lr),
        'pion_clip_lr': None if args.pion_clip_lr is None else float(args.pion_clip_lr),
        'bcd_pion': bool(args.bcd_pion),
        'bcd_mode': str(args.bcd_mode),
        'bcd_couple': bool(args.bcd_couple),
        'bcd_sigma_min': float(args.bcd_sigma_min),
        'bcd_sigma_max': float(args.bcd_sigma_max),
        'bcd_spectrum_lr': None if args.bcd_spectrum_lr is None else float(args.bcd_spectrum_lr),
        'bcd_spectrum_every': int(args.bcd_spectrum_every),
        'bcd_rho_max': float(args.bcd_rho_max),
        'bcd_couple_lr': None if args.bcd_couple_lr is None else float(args.bcd_couple_lr),
        'bcd_couple_every': int(args.bcd_couple_every),
        'net_activation': str(args.net_activation),
        'net_width': int(args.net_width),
    }
    if args.cayley:
        resolved_hyperparameters.update({
            'cayley': True,
            'cayley_learning_rate': float(args.learning_rate if args.cayley_learning_rate is None else args.cayley_learning_rate),
            'cayley_init': args.cayley_init,
            'cayley_init_gain': args.cayley_init_gain,
            'cayley_init_std': float(args.cayley_init_std),
        })
    resolved_hyperparameters.update(
        alignment_protocol(args.env, args.algorithm, args.norm_adv,
                           pion_exponential=args.pion_exponential,
                           pion_mode=args.pion_mode)
    )
    if args.cbp_replacement_rate > 0:
        resolved_hyperparameters.update(CBP_PROTOCOL)
    if args.spectral_reg > 0:
        resolved_hyperparameters.update(SPECTRAL_PROTOCOL)
    if args.redo_threshold is not None:
        resolved_hyperparameters.update(REDO_PROTOCOL)
    if 'metaworld' in args.env.lower():
        resolved_hyperparameters['metaworld_protocol'] = 'tanh_interventions_v2'
    elif 'atari' in args.env.lower():
        resolved_hyperparameters.update({
            'atari_game': args.atari_game,
            'atari_start_mode': int(args.atari_start_mode),
            'atari_num_tasks': int(args.atari_num_tasks),
            'atari_requested_task_steps': int(args.atari_task_steps),
            'atari_effective_task_steps': int(
                args.atari_effective_task_steps
            ),
            'atari_base_frameskip': int(args.atari_base_frameskip),
            'atari_frame_skip': int(args.atari_frame_skip),
            'atari_noop_max': int(args.atari_noop_max),
            'atari_eval_max_steps': int(args.atari_eval_max_steps),
            'atari_encoder_hidden_size': 512,
            'task_eval_episodes': int(args.task_eval_episodes),
            'eval_freq': int(args.eval_freq),
            'test_run': bool(args.test_run),
        })
    elif 'procgen' in args.env.lower():
        resolved_hyperparameters.update({
            'procgen_env_name': str(args.procgen_env_name),
            'procgen_start_level': int(args.procgen_start_level),
            'procgen_num_levels': int(args.procgen_num_levels),
            'procgen_requested_level_steps': int(
                args.procgen_level_steps
            ),
            'procgen_effective_level_steps': int(args.change_freq),
            'procgen_distribution_mode': str(
                args.procgen_distribution_mode
            ),
            'procgen_reward_gamma': float(args.procgen_reward_gamma),
            'procgen_reward_norm_reset_period': int(args.procgen_reward_norm_reset_period),
            'task_eval_episodes': int(args.task_eval_episodes),
            'eval_freq': int(args.eval_freq),
            'test_run': bool(args.test_run),
        })
    metric_logger.metrics['resolved_hyperparameters'].append(
        resolved_hyperparameters
    )


    env = config_obj.env_class(**env_parameters)
    if 'metaworld' in args.env.lower():
        # The logger keeps this dictionary by reference, so both the result
        # pickle and the startup JSON receive the same effective environment.
        resolved_hyperparameters.update(_metaworld_environment_metadata(env, args))

    agent_parameters.update({"env": env})  # use 'env' to pass to agent
    agent_parameters.update({"device": device})
    agent = config_obj.agent_class(**agent_parameters)

    # Save the resolved run configuration before collecting any transitions.
    # Read actual agent/optimizer values as constructors can derive batch sizes
    # or choose AdamW; CLI defaults alone are not a complete experiment record.
    configuration_path = save_run_configuration(
        save_path, save_tag,
        args=args,
        agent=agent,
        agent_parameters=agent_parameters,
        env_parameters=env_parameters,
        resolved_hyperparameters=resolved_hyperparameters,
        run_seed=run_seed,
        experiment_id=experiment_id,
        experiment_label=experiment_label,
        command_line=[sys.executable, *sys.argv],
    )
    print(f"Hidden activation: {agent.agent_networks.activation}")
    print(f"Final run configuration: {configuration_path}")

    obs, _ = env.reset()  # match the gymnasium interface

    progress_logger = TrainingProgressLogger(
        run_steps=num_steps_per_run,
        task_steps=args.change_freq,
        algorithm=args.algorithm,
        experiment_id=experiment_id,
        seed=run_seed,
        env_name=args.env,
        start_time=start_time,
        interval_seconds=args.log_interval_seconds,
        warmup_steps=args.num_envs * args.rollout_num_steps,
    )

    def run_evaluation(total_num_steps, *, kind='periodic', task_metadata=None):
        # Capture the actual evaluation target before evaluate_agent/reset.
        # Some older environments switch inside step(), not at reset().
        evaluation_metadata = task_metadata or _current_task_metadata(
            env, total_num_steps=total_num_steps, change_freq=args.change_freq
        )
        evaluation_started_at = progress_logger.evaluation_start(
            total_num_steps, evaluation_metadata,
            kind=kind, episodes=args.task_eval_episodes,
        )
        python_rng_state = random.getstate()
        numpy_rng_state = np.random.get_state()
        torch_rng_state = torch.get_rng_state()
        cuda_rng_state = (
            torch.cuda.get_rng_state(device) if device.type == 'cuda' else None
        )
        try:
            eval_results = env.evaluate_agent(agent, args.task_eval_episodes)
        finally:
            random.setstate(python_rng_state)
            np.random.set_state(numpy_rng_state)
            torch.set_rng_state(torch_rng_state)
            if cuda_rng_state is not None:
                torch.cuda.set_rng_state(cuda_rng_state, device)
        eval_metrics = _summarize_evaluation(eval_results)
        eval_metrics['runtime'] = (time.perf_counter() - start_time) / 60

        if 'metaworld' in env_parameters['env'] or 'gridworld' in env_parameters['env']:
            if hasattr(env, 'obs_mean'):
                eval_metrics['obs_running_mean'] = env.obs_mean
                eval_metrics['obs_running_var'] = env.obs_var
        elif 'dmc' in env_parameters['env']:
            eval_metrics['obs_running_mean'] = env.obs_mean
            eval_metrics['obs_running_var'] = env.obs_var

        if 'gridworld' in env_parameters['env']:
            eval_metrics['goal_location'] = env.goal_states[0][0]
            eval_metrics['optimal_eval_steps_one_room'] = eval_results['optimal_length']

        metadata = _current_task_metadata(
            env, total_num_steps=total_num_steps, change_freq=args.change_freq
        )
        progress_logger.evaluation_end(
            total_num_steps, evaluation_metadata,
            kind=kind, metrics=eval_metrics,
            episode_returns=eval_results['episodic_returns'],
            started_at=evaluation_started_at,
        )
        return eval_results, eval_metrics, metadata

    i_step = 0
    step_increment = int(getattr(env, 'step_increment', 1))
    if step_increment <= 0:
        raise ValueError('Environment step_increment must be positive')
    is_atari_run = 'atari' in args.env.lower()
    is_image_run = is_atari_run or 'procgen' in args.env.lower()
    atari_batch_size = args.num_envs * args.rollout_num_steps
    atari_iterations_per_task = (
        args.change_freq // atari_batch_size if is_atari_run else None
    )

    def scalar_episode_value(value, value_type=float):
        array = np.asarray(value)
        if array.size == 0:
            raise ValueError('Episode statistic must not be empty')
        return value_type(array.reshape(-1)[0])

    if metric_logger.save_model_freq > 0:  # there's an option not to save models
        metric_logger.save_metrics(option='model',
                                        agent=agent,
                                        total_num_steps=i_step,
                                        save_path=save_path,
                                        save_tag=save_tag)

    plasticity_logger = None
    if args.plasticity_metrics:
        from plasticity import PlasticityRecorder, run_metadata
        plasticity_logger = PlasticityRecorder(
            agent, os.path.join(save_path, f'plasticity_{save_tag}'),
            run_metadata(args, run_seed=run_seed, experiment_id=experiment_id,
                         experiment_label=experiment_label),
            interval=args.plasticity_interval, sample_size=args.plasticity_samples,
            dormant_threshold=args.plasticity_dormant_threshold,
            saturation_threshold=args.plasticity_saturation_threshold,
            rank_rtol=args.plasticity_rank_rtol, rank_atol=args.plasticity_rank_atol,
        )
        print(f'MetaWorld plasticity diagnostics: {plasticity_logger.directory}', flush=True)

    last_logged_task = None
    progress_online_return_mean_5 = None
    while i_step < num_steps_per_run:
        # Snapshot before step(): auto-switching environments may already be
        # on the next task by the time that transition has finished.
        active_task_metadata = _current_task_metadata(
            env, total_num_steps=i_step, change_freq=args.change_freq
        )
        active_task_key = (
            active_task_metadata['task_id'], active_task_metadata['task_name']
        )
        if active_task_key != last_logged_task:
            progress_logger.progress(
                i_step, active_task_metadata, event='TASK START', force=True
            )
            last_logged_task = active_task_key
        if (
            is_atari_run
            and args.anneal_lr
            and agent.step == 0
        ):
            local_steps = int(getattr(env, 'steps_in_task', 0))
            iteration = local_steps // atari_batch_size + 1
            fraction = max(
                0.0,
                1.0 - (iteration - 1.0) / atari_iterations_per_task,
            )
            for parameter_group in agent.optimizer.param_groups:
                initial_lr = (parameter_group.get('initial_lr', args.learning_rate)
                              if args.cayley else args.learning_rate)
                parameter_group['lr'] = fraction * initial_lr

        if plasticity_logger is not None:
            plasticity_logger.before_transition(active_task_metadata, i_step, env)
        actions = agent.act(obs)
        next_obs, rewards, terminateds, truncateds, infos = env.step(actions)

        # TRY NOT TO MODIFY: save data to replay buffer; handle `terminal_observation`
        # also updates parameters
        agent.update(obs, next_obs, actions, rewards, terminateds, truncateds, infos)
        if plasticity_logger is not None:
            plasticity_path = plasticity_logger.after_transition(i_step + step_increment, env)
            if plasticity_path is not None:
                print(f'PLASTICITY step={i_step + step_increment} '
                      f'task={active_task_metadata["task_id"]}: {plasticity_path}', flush=True)

        obs = next_obs
        total_num_steps = min(i_step + step_increment, num_steps_per_run)
        if isinstance(infos, dict) and infos.get('task_boundary', False):
            transition_task_metadata = {
                'task_id': int(infos['completed_task_id']),
                'task_name': str(infos['completed_task_name']),
            }
        else:
            # A completed transition belongs to the task that produced it.
            # MetaWorld can already have switched tasks inside env.step().
            transition_task_metadata = active_task_metadata

        vector_episode_infos = _completed_vector_episode_infos(
            infos, args.num_envs
        )
        for episode_info in vector_episode_infos:
            metric_logger.save_metrics(
                'episode',
                episode_return=scalar_episode_value(
                    episode_info['episode']['r'], float
                ),
                episode_length=scalar_episode_value(
                    episode_info['episode']['l'], int
                ),
                step=total_num_steps,
                episode_task_id=transition_task_metadata['task_id'],
                episode_task_name=transition_task_metadata['task_name'],
            )

        scalar_environment = np.asarray(terminateds).ndim == 0
        if scalar_environment and isinstance(infos, dict) and 'episode' in infos:
            if env_parameters['local_run']:
                print(
                    f"global_step={total_num_steps}, "
                    f"episodic_return={infos['episode']['r']}"
                )
            metric_logger.save_metrics(
                'episode',
                episode_return=scalar_episode_value(infos['episode']['r'], float),
                episode_length=scalar_episode_value(infos['episode']['l'], int),
                step=total_num_steps,
                episode_task_id=transition_task_metadata['task_id'],
                episode_task_name=transition_task_metadata['task_name'],
            )

        # Match the saved global rolling-five window, including episodes that
        # finished on this step. Refresh only when new episodes are recorded.
        if is_image_run and (
            vector_episode_infos
            or (scalar_environment and isinstance(infos, dict) and 'episode' in infos)
        ):
            progress_online_return_mean_5 = float(np.mean(
                metric_logger.metrics['return'][-5:]
            ))

        is_task_boundary = isinstance(infos, dict) and infos.get('task_boundary', False)
        progress_logger.progress(
            total_num_steps,
            transition_task_metadata if is_task_boundary else active_task_metadata,
            force=(i_step == 0 or total_num_steps % metric_logger.save_freq == 0
                   or is_task_boundary),
            online_return_mean_5=progress_online_return_mean_5,
        )

        task_boundary_evaluated = False
        task_boundary_reset = False
        if isinstance(infos, dict) and infos.get('task_boundary', False):
            eval_results, task_metrics, _ = run_evaluation(
                total_num_steps, kind='task_end',
                task_metadata=transition_task_metadata,
            )
            task_id = infos['completed_task_id']
            task_name = infos['completed_task_name']
            task_metrics.update({
                'eval_step': total_num_steps,
                'eval_task_id': task_id,
                'eval_task_name': task_name,
                'task_end_evaluation': True,
            })
            completed_returns = [
                float(episode_return)
                for episode_return, episode_task_id in zip(
                    metric_logger.metrics.get('return', []),
                    metric_logger.metrics.get('episode_task_id', []),
                )
                if int(episode_task_id) == int(task_id)
            ]
            recent_completed_returns = np.asarray(
                completed_returns[-5:], dtype=np.float64
            )
            if recent_completed_returns.size:
                task_metrics.update({
                    'online_return_mean_5_at_task_end': float(
                        np.mean(recent_completed_returns)
                    ),
                    'online_return_min_5_at_task_end': float(
                        np.min(recent_completed_returns)
                    ),
                    'online_return_max_5_at_task_end': float(
                        np.max(recent_completed_returns)
                    ),
                })
            metric_logger.save_metrics('eval', **task_metrics)
            sample_key = (
                'successes' if 'mean_eval_success' in task_metrics
                else 'episodic_returns'
            )
            metric_logger.record_task_performance(
                task_id=task_id,
                task_name=task_name,
                total_num_steps=total_num_steps,
                evaluation_metrics=task_metrics,
                num_samples=len(eval_results[sample_key]),
                episode_returns=eval_results.get('episodic_returns'),
                episode_lengths=eval_results.get('episode_steps'),
            )
            performance_key = (
                'mean_eval_success' if 'mean_eval_success' in task_metrics
                else 'mean_eval_return'
            )
            task_end_message = (
                f"[TASK END] algorithm={args.algorithm} config={experiment_id} "
                f"seed={run_seed} task={task_id}/{progress_logger.task_count} "
                f"name={task_name} global_step={total_num_steps:,}/{num_steps_per_run:,} "
                f"{performance_key}={task_metrics[performance_key]:.3f}"
            )
            if recent_completed_returns.size:
                task_end_message += (
                    " "
                    f"online_return_mean_5="
                    f"{task_metrics['online_return_mean_5_at_task_end']:.3f}"
                )
            print(task_end_message, flush=True)
            # Continual image benchmarks are long; keep a recoverable snapshot
            # at every task boundary instead of waiting for the full sequence.
            metric_logger.save_to_file(save_path, save_tag=save_tag)
            task_boundary_evaluated = True
            # Atari is vectorized, so unlike the older single-environment path
            # it must be reset explicitly after evaluation to activate the
            # deferred mode switch.
            obs, _ = env.reset()
            task_boundary_reset = True

        ## For single (non-vector) envs
        if scalar_environment:
            if (bool(terminateds) or bool(truncateds)) and not task_boundary_reset:
                obs, _ = env.reset()

        if i_step == 0 or total_num_steps % metric_logger.save_freq == 0:
            save_metrics = {
                'train_step': total_num_steps,
                'train_task_id': transition_task_metadata['task_id'],
                'train_task_name': transition_task_metadata['task_name'],
            }

            recent_returns = metric_logger.metrics.get('return', [])[-5:]
            if recent_returns:
                recent_returns = np.asarray(recent_returns, dtype=np.float64)
                save_metrics.update({
                    'online_return_step': total_num_steps,
                    'online_return_mean_5': float(np.mean(recent_returns)),
                    'online_return_min_5': float(np.min(recent_returns)),
                    'online_return_max_5': float(np.max(recent_returns)),
                })

            if agent_parameters['base_algorithm'] == 'ppo_agent':
                if agent.explained_var is not None:
                    save_metrics['explained_var'] = agent.explained_var
                    save_metrics['entropy'] = agent.entropy
                    logged_values = agent.get_log_quantities(
                        lightweight=getattr(agent, 'image_network', False)
                    )
                    save_metrics.update(logged_values)
                    metrics = ['loss', 'actor_matrix_stable_rank', 'critic_matrix_stable_rank', 'actor_weight_norms', 'critic_weight_norms']
                    # print({k:v for k,v in save_metrics.items() if k in metrics})
                #
                metric_logger.save_metrics('standard', **save_metrics)


        should_periodically_evaluate = args.eval_freq > 0 and (
            i_step == 0 or total_num_steps % args.eval_freq == 0
        )
        if should_periodically_evaluate and not task_boundary_evaluated:
            _, save_metrics, task_metadata = run_evaluation(total_num_steps)
            save_metrics.update({
                'eval_step': total_num_steps,
                'eval_task_id': task_metadata['task_id'],
                'eval_task_name': task_metadata['task_name'],
                'task_end_evaluation': False,
            })

            if 'gridworld' in env_parameters['env']:
                print(
                    f"{total_num_steps} eval steps mean "
                    f"{save_metrics['mean_eval_steps']} best "
                    f"{save_metrics['best_eval_steps']} optimal "
                    f"{save_metrics['optimal_eval_steps_one_room']}"
                )

            metric_logger.save_metrics('eval', **save_metrics)

            if args.wandb:
                log = {'eval_return': save_metrics.get('mean_eval_return')}
                if 'mean_eval_success' in save_metrics:
                    log['success_rate'] = save_metrics['mean_eval_success']
                wandb.log(log, step=int(total_num_steps))

        if metric_logger.save_model_freq > 0:  # there's an option not to save models
            if total_num_steps % metric_logger.save_model_freq == 0:
                # extra_log = {}

                metric_logger.save_metrics(option='model',
                                                agent=agent,
                                                total_num_steps=total_num_steps,
                                                # **extra_log,
                                                save_path=save_path,
                                                save_tag=save_tag)
                if agent_parameters['base_algorithm'] == 'ppo_agent':  # save states for checking later
                    metric_logger.save_metrics(option='states', agent=agent,
                                                    total_num_steps=total_num_steps,
                                                    states=agent.obs.clone().detach(),
                                                    save_path=save_path, save_tag=save_tag)

        sys.stdout.flush()
        sys.stderr.flush()

        i_step = total_num_steps


    if plasticity_logger is not None:
        plasticity_logger.finish(i_step, env)

    metric_logger.finalize_task_performance(
        change_freq=args.change_freq, num_steps=num_steps_per_run
    )

    # save data
    metric_logger.save_to_file(save_path, save_tag=save_tag)

    if hasattr(env, 'close'):
        env.close()


    progress_logger.finish(i_step)

    if args.wandb:
        wandb.finish()

    sys.stdout.flush()
    sys.stderr.flush()
    return metric_logger



if __name__ == "__main__":
    main()
