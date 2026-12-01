"""Continual Procgen benchmark compatible with the project's Gymnasium loop.

The protocol follows C-CHAIN's continual Procgen experiment: train on one
fixed Procgen level at a time, use hard-mode 64x64 RGB observations, and move
through consecutive level seeds without resetting the agent or optimizer.
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym


PROCGEN_ENV_NAMES = {
    "bigfish",
    "bossfight",
    "caveflyer",
    "chaser",
    "climber",
    "coinrun",
    "dodgeball",
    "fruitbot",
    "heist",
    "jumper",
    "leaper",
    "maze",
    "miner",
    "ninja",
    "plunder",
    "starpilot",
}


def _load_procgen_env_class():
    try:
        from procgen import ProcgenEnv
    except ImportError as exc:
        raise ImportError(
            "The Procgen benchmark requires procgen 0.10.7. See the Procgen "
            "installation section in README.md."
        ) from exc
    return ProcgenEnv


class _RunningMeanStd:
    """Scalar running moments used by C-CHAIN's VecNormalize wrapper."""

    def __init__(self, epsilon: float = 1e-4):
        self.mean = np.zeros((), dtype=np.float64)
        self.var = np.ones((), dtype=np.float64)
        self.count = float(epsilon)

    def update(self, values) -> None:
        values = np.asarray(values, dtype=np.float64)
        batch_mean = np.mean(values, axis=0)
        batch_var = np.var(values, axis=0)
        batch_count = values.shape[0]

        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total_count
        first_moment = self.var * self.count
        second_moment = batch_var * batch_count
        combined = (
            first_moment
            + second_moment
            + np.square(delta) * self.count * batch_count / total_count
        )
        self.mean = new_mean
        self.var = combined / total_count
        self.count = total_count


class _ProcgenLevelEnv:
    """Adapt Procgen's one-element VecEnv API to a Gymnasium-style env."""

    def __init__(
        self,
        env_name: str,
        level_seed: int,
        distribution_mode: str,
        normalize_rewards: bool = True,
        reward_gamma: float = 0.99,
        reward_norm_reset_period: int = 1000,
    ):
        procgen_env_class = _load_procgen_env_class()
        self.raw_env = procgen_env_class(
            num_envs=1,
            env_name=env_name,
            start_level=int(level_seed),
            num_levels=1,
            distribution_mode=distribution_mode,
        )
        self.env_name = env_name
        self.level_seed = int(level_seed)
        self.normalize_rewards = bool(normalize_rewards)
        self.reward_gamma = float(reward_gamma)
        self.reward_norm_reset_period = int(reward_norm_reset_period)

        self.action_space = gym.spaces.Discrete(int(self.raw_env.action_space.n))
        self.observation_space = gym.spaces.Box(
            low=0.0,
            high=1.0,
            shape=(3, 64, 64),
            dtype=np.float32,
        )

        self._return_rms = _RunningMeanStd()
        self._discounted_return = 0.0
        self._episode_return = 0.0
        self._episode_length = 0
        self._steps = 0
        self._autoreset_observation = None

    @staticmethod
    def _process_observation(observation):
        if isinstance(observation, dict):
            observation = observation["rgb"]
        observation = np.asarray(observation)
        if observation.ndim == 4:
            if observation.shape[0] != 1:
                raise ValueError("The adapter expects exactly one Procgen environment")
            observation = observation[0]
        if observation.shape == (64, 64, 3):
            observation = observation.transpose(2, 0, 1)
        if observation.shape != (3, 64, 64):
            raise ValueError(
                f"Expected a 64x64 RGB Procgen observation, got {observation.shape}"
            )
        return np.ascontiguousarray(observation, dtype=np.float32) / 255.0

    def reset(self, *, seed=None, options=None):
        del options
        if seed is not None:
            self.action_space.seed(seed)
        self._discounted_return = 0.0
        self._episode_return = 0.0
        self._episode_length = 0
        if self._autoreset_observation is not None:
            observation = self._autoreset_observation
            self._autoreset_observation = None
        else:
            observation = self._process_observation(self.raw_env.reset())
        return observation, {}

    def _training_reward(self, raw_reward: float, done: bool) -> float:
        if not self.normalize_rewards:
            return raw_reward

        self._discounted_return = (
            self._discounted_return * self.reward_gamma + raw_reward
        )
        self._return_rms.update(np.asarray([self._discounted_return]))
        reward = np.clip(
            raw_reward / np.sqrt(self._return_rms.var + 1e-8), -10.0, 10.0
        )
        if done or (
            self.reward_norm_reset_period > 0
            and self._steps % self.reward_norm_reset_period == 0
        ):
            self._discounted_return = 0.0
        return float(reward)

    def step(self, action):
        action_array = np.asarray(action)
        if action_array.size != 1:
            raise ValueError(f"Expected one discrete action, got shape {action_array.shape}")
        vector_action = np.asarray([int(action_array.reshape(-1)[0])], dtype=np.int32)
        observation, rewards, dones, infos = self.raw_env.step(vector_action)

        raw_reward = float(np.asarray(rewards).reshape(-1)[0])
        done = bool(np.asarray(dones).reshape(-1)[0])
        if isinstance(infos, (list, tuple, np.ndarray)):
            info = dict(infos[0])
        else:
            info = dict(infos)

        self._steps += 1
        self._episode_return += raw_reward
        self._episode_length += 1
        processed_observation = self._process_observation(observation)
        info["env_reward"] = raw_reward

        if done:
            info["episode"] = {
                "r": float(self._episode_return),
                "l": int(self._episode_length),
            }
            self._episode_return = 0.0
            self._episode_length = 0
            # Procgen auto-resets. Reuse that observation when the outer loop
            # calls reset instead of issuing a redundant manual reset.
            self._autoreset_observation = processed_observation

        reward = self._training_reward(raw_reward, done)
        return processed_observation, reward, done, False, info

    def close(self):
        self.raw_env.close()


class ProcgenSequenceEnv:
    """Sequence of fixed Procgen levels with deferred task switching."""

    def __init__(
        self,
        change_freq: int = 2_000_000,
        procgen_env_name: str = "starpilot",
        procgen_start_level: int = 20,
        procgen_num_levels: int = 5,
        procgen_distribution_mode: str = "hard",
        procgen_reward_gamma: float = 0.99,
        procgen_reward_norm_reset_period: int = 1000,
        seed: int | None = None,
        *args,
        **kwargs,
    ):
        del args, kwargs
        if procgen_env_name not in PROCGEN_ENV_NAMES:
            raise ValueError(
                f"Unknown Procgen game '{procgen_env_name}'. "
                f"Choose one of {sorted(PROCGEN_ENV_NAMES)}"
            )
        if int(change_freq) <= 0:
            raise ValueError("change_freq must be positive")
        if int(procgen_num_levels) <= 0:
            raise ValueError("procgen_num_levels must be positive")
        if int(procgen_start_level) < 0:
            raise ValueError("procgen_start_level must be non-negative")
        if int(procgen_reward_norm_reset_period) < 0:
            raise ValueError("procgen_reward_norm_reset_period must be non-negative")

        self.env_name = procgen_env_name
        self.start_level = int(procgen_start_level)
        self.num_levels = int(procgen_num_levels)
        self.distribution_mode = procgen_distribution_mode
        self.change_freq = int(change_freq)
        self.reward_gamma = float(procgen_reward_gamma)
        self.reward_norm_reset_period = int(procgen_reward_norm_reset_period)
        self.seed = seed

        self.timestep_counter = 0
        self.steps_in_task = 0
        self.task_index = 0
        self.task_counter = 1
        self._pending_task_switch = False
        self._task_boundary_emitted = False
        self.env = self._make_level_env(self.current_level_seed)
        if seed is not None:
            self.env.action_space.seed(seed)
        print(f"TASK {self.task_counter}  Procgen {self.current_task_name}")

    @property
    def current_level_seed(self) -> int:
        return self.start_level + self.task_index

    @property
    def current_task_name(self) -> str:
        return f"{self.env_name}:level_{self.current_level_seed}"

    def current_task_metadata(self) -> dict:
        return {
            "task_id": self.task_counter,
            "task_name": self.current_task_name,
            "level_seed": self.current_level_seed,
        }

    @property
    def action_space(self):
        return self.env.action_space

    @property
    def observation_space(self):
        return self.env.observation_space

    def _make_level_env(self, level_seed: int, normalize_rewards: bool = True):
        return _ProcgenLevelEnv(
            env_name=self.env_name,
            level_seed=level_seed,
            distribution_mode=self.distribution_mode,
            normalize_rewards=normalize_rewards,
            reward_gamma=self.reward_gamma,
            reward_norm_reset_period=self.reward_norm_reset_period,
        )

    def _advance_task(self) -> None:
        if self.task_index + 1 >= self.num_levels:
            self._pending_task_switch = False
            return
        self.env.close()
        self.task_index += 1
        self.task_counter += 1
        self.steps_in_task = 0
        self.env = self._make_level_env(self.current_level_seed)
        if self.seed is not None:
            self.env.action_space.seed(self.seed + self.task_index)
        self._pending_task_switch = False
        self._task_boundary_emitted = False
        print(f"TASK {self.task_counter}  Procgen {self.current_task_name}")

    def reset(self, *, seed=None, options=None):
        if self._pending_task_switch:
            self._advance_task()
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.timestep_counter += 1
        self.steps_in_task += 1

        if not self._task_boundary_emitted and self.steps_in_task >= self.change_freq:
            completed = self.current_task_metadata()
            info.update(
                {
                    "task_boundary": True,
                    "completed_task_id": completed["task_id"],
                    "completed_task_name": completed["task_name"],
                    "completed_level_seed": completed["level_seed"],
                }
            )
            # Preserve the underlying episode's done flags. The task boundary
            # requests a deferred reset independently of PPO's bootstrap mask.
            self._pending_task_switch = self.task_index + 1 < self.num_levels
            self._task_boundary_emitted = True

        return observation, reward, terminated, truncated, info

    def evaluate_agent(self, agent, num_eval_episodes: int = 10):
        """Evaluate raw episodic return on the current fixed level."""
        if num_eval_episodes <= 0:
            raise ValueError("num_eval_episodes must be positive")

        test_env = self._make_level_env(
            self.current_level_seed, normalize_rewards=False
        )
        episodic_returns = []
        episode_steps = []
        observation, _ = test_env.reset(seed=self.seed)
        agent.eval()
        total_eval_steps = 0
        max_eval_steps = int(num_eval_episodes) * 100_000
        try:
            while len(episodic_returns) < num_eval_episodes:
                action = agent.act(observation)
                observation, _, terminated, truncated, info = test_env.step(action)
                total_eval_steps += 1
                if "episode" in info:
                    episodic_returns.append(float(info["episode"]["r"]))
                    episode_steps.append(int(info["episode"]["l"]))
                if terminated or truncated:
                    observation, _ = test_env.reset()
                if total_eval_steps >= max_eval_steps:
                    raise RuntimeError(
                        "Procgen evaluation did not finish the requested episodes"
                    )
        finally:
            agent.train()
            test_env.close()

        return {
            "episodic_returns": episodic_returns,
            "episode_steps": episode_steps,
        }

    def close(self):
        self.env.close()
