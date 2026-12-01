"""FAME-style continual Atari benchmark.

The benchmark treats the modes of one Atari game as consecutive tasks.  Its
training preprocessing intentionally matches ``FAME-main/Atari/run_ppo.py``:

``RecordEpisodeStatistics -> Noop(30) -> MaxAndSkip(4) -> EpisodicLife ->
FireReset (when needed) -> sign reward -> Resize(84) -> Grayscale -> Stack(4)``.

FAME creates ``ALE/*-v5`` without overriding its base frame skip (four in the
target ALE version), and then applies another four-frame MaxAndSkip wrapper.
That behavior is retained by the defaults below; the two frame-skip values are
separate parameters so an experiment can deliberately change it.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from typing import Any

import gymnasium as gym
import numpy as np


ATARI_TASKS = {
    "ALE/SpaceInvaders-v5": tuple(range(10)),
    "ALE/Freeway-v5": tuple(range(8)),
}

ATARI_GAME_IDS = {
    "spaceinvaders": "ALE/SpaceInvaders-v5",
    "space_invaders": "ALE/SpaceInvaders-v5",
    "freeway": "ALE/Freeway-v5",
}

_ALE_REGISTERED = False


def _register_ale_environments() -> None:
    """Import and register ALE only when a real Atari env is requested."""
    global _ALE_REGISTERED
    if _ALE_REGISTERED:
        return
    try:
        import ale_py
    except ImportError as exc:
        raise ImportError(
            "The Atari benchmark requires ale-py (including Atari ROMs). "
            "Install the dependencies listed in reqs_atari.txt."
        ) from exc

    # Gymnasium >= 1.0 no longer imports third-party environment packages as a
    # registration side effect, so its documented explicit registration call
    # is required.  Importing ale_py remains sufficient on older Gymnasium.
    register_envs = getattr(gym, "register_envs", None)
    if register_envs is not None:
        register_envs(ale_py)
    _ALE_REGISTERED = True


def _default_env_factory(
    *,
    env_id: str,
    mode: int,
    frameskip: int | None,
    render_mode: str | None,
):
    _register_ale_environments()
    kwargs: dict[str, Any] = {"mode": int(mode)}
    if frameskip is not None:
        kwargs["frameskip"] = int(frameskip)
    if render_mode is not None:
        kwargs["render_mode"] = render_mode
    return gym.make(env_id, **kwargs)


def _gym_wrapper(*names: str):
    for name in names:
        wrapper = getattr(gym.wrappers, name, None)
        if wrapper is not None:
            return wrapper
    raise ImportError(
        "This Atari benchmark requires a Gymnasium version providing "
        f"one of these wrappers: {', '.join(names)}"
    )


def _load_atari_wrappers() -> dict[str, Callable]:
    """Load the FAME/CleanRL wrapper set without importing SB3 at module load."""
    try:
        from stable_baselines3.common.atari_wrappers import (
            ClipRewardEnv,
            EpisodicLifeEnv,
            FireResetEnv,
            MaxAndSkipEnv,
            NoopResetEnv,
        )
    except ImportError as exc:
        raise ImportError(
            "The Atari benchmark requires stable-baselines3 for the same "
            "Atari wrappers used by FAME. Install reqs_atari.txt."
        ) from exc

    return {
        "record_episode_statistics": gym.wrappers.RecordEpisodeStatistics,
        "noop_reset": NoopResetEnv,
        "max_and_skip": MaxAndSkipEnv,
        "episodic_life": EpisodicLifeEnv,
        "fire_reset": FireResetEnv,
        "clip_reward": ClipRewardEnv,
        "resize": _gym_wrapper("ResizeObservation"),
        "grayscale": _gym_wrapper(
            "GrayscaleObservation", "GrayScaleObservation"
        ),
        "frame_stack": _gym_wrapper("FrameStackObservation", "FrameStack"),
    }


class _Float32CHWObservation(gym.ObservationWrapper):
    """Expose four grayscale frames as contiguous float32 CHW in [0, 1]."""

    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(
            low=0.0,
            high=1.0,
            shape=(4, 84, 84),
            dtype=np.float32,
        )

    def observation(self, observation):
        original = np.asarray(observation)

        # Gymnasium's frame-stack and grayscale wrapper names changed, but the
        # two versions produce one of the shapes handled below.
        if original.shape == (4, 84, 84, 1):
            original = original[..., 0]
        elif original.shape == (4, 1, 84, 84):
            original = original[:, 0]
        elif original.shape == (84, 84, 4):
            original = original.transpose(2, 0, 1)
        if original.shape != (4, 84, 84):
            raise ValueError(
                "Expected four stacked 84x84 grayscale Atari frames, got "
                f"{original.shape}"
            )

        result = np.asarray(original, dtype=np.float32)
        if np.issubdtype(original.dtype, np.integer) or (
            result.size and float(np.max(result)) > 1.0
        ):
            result = result / 255.0
        return np.ascontiguousarray(np.clip(result, 0.0, 1.0))


def _apply_frame_stack(wrapper: Callable, env, stack_size: int):
    """Call both the Gymnasium 1.1 and pre-1.0 FrameStack signatures."""
    try:
        return wrapper(env, stack_size=stack_size)
    except TypeError:
        return wrapper(env, stack_size)


def _make_wrapped_atari_env(
    *,
    env_id: str,
    mode: int,
    training: bool,
    env_index: int,
    base_frameskip: int | None,
    frame_skip: int,
    noop_max: int,
    env_factory: Callable,
    render_mode: str | None = None,
):
    """Construct one FAME-compatible training or evaluation environment."""
    del env_index  # Kept in the factory API for injected per-worker envs.
    env = env_factory(
        env_id=env_id,
        mode=int(mode),
        frameskip=base_frameskip,
        render_mode=render_mode,
    )
    wrappers = _load_atari_wrappers()

    # RecordEpisodeStatistics must stay inside EpisodicLife and ClipReward so
    # completed episodes retain the real game return rather than sign rewards.
    env = wrappers["record_episode_statistics"](env)
    if training:
        env = wrappers["noop_reset"](env, noop_max=noop_max)
    env = wrappers["max_and_skip"](env, skip=frame_skip)
    if training:
        env = wrappers["episodic_life"](env)
        action_meanings = getattr(env.unwrapped, "get_action_meanings", lambda: ())()
        if "FIRE" in action_meanings:
            env = wrappers["fire_reset"](env)
        env = wrappers["clip_reward"](env)

    env = wrappers["resize"](env, (84, 84))
    env = wrappers["grayscale"](env)
    env = _apply_frame_stack(wrappers["frame_stack"], env, 4)
    return _Float32CHWObservation(env)


def _make_sync_vector_env(env_fns: Sequence[Callable]):
    """Use same-step autoreset so terminal raw returns appear in final_info."""
    parameters = inspect.signature(gym.vector.SyncVectorEnv).parameters
    autoreset_mode = getattr(gym.vector, "AutoresetMode", None)
    if "autoreset_mode" in parameters and autoreset_mode is not None:
        return gym.vector.SyncVectorEnv(
            env_fns,
            autoreset_mode=autoreset_mode.SAME_STEP,
        )
    # Gymnasium 0.29 used same-step autoreset by default and had final_info.
    return gym.vector.SyncVectorEnv(env_fns)


class _SingleSpaceVectorAdapter:
    """Delegate vector operations while exposing spaces for one worker.

    The existing PPO agent reads ``sequence_env.env.action_space`` and builds
    buffers using its separately configured ``num_envs``.  Exposing the single
    spaces here gives it the CleanRL/FAME contract without pretending the
    vector action space is a continuous Box/MultiDiscrete policy target.
    """

    def __init__(self, vector_env):
        self.vector_env = vector_env
        self.num_envs = int(vector_env.num_envs)
        self.action_space = vector_env.single_action_space
        self.observation_space = vector_env.single_observation_space
        self.single_action_space = vector_env.single_action_space
        self.single_observation_space = vector_env.single_observation_space

    def reset(self, *, seed=None, options=None):
        return self.vector_env.reset(seed=seed, options=options)

    def step(self, actions):
        return self.vector_env.step(actions)

    def close(self):
        return self.vector_env.close()

    def __getattr__(self, name):
        return getattr(self.vector_env, name)


def _normalise_final_info(infos: dict) -> dict:
    """Replace vector final_info sentinels with dictionaries for the logger."""
    if "final_info" not in infos:
        return infos
    infos = dict(infos)
    final_info = infos["final_info"]
    if isinstance(final_info, np.ndarray):
        final_info = final_info.copy()
        for index, item in enumerate(final_info):
            if item is None:
                final_info[index] = {}
    elif isinstance(final_info, (list, tuple)):
        final_info = [{} if item is None else item for item in final_info]
    infos["final_info"] = final_info
    return infos


class AtariSequenceEnv:
    """A sequence of Atari game modes trained with parallel environments.

    ``change_freq`` is measured in environment samples, not vector API calls.
    Thus one call to :meth:`step` advances the task by ``num_envs`` samples.
    A task switch is deferred until :meth:`reset`, allowing the caller to run a
    task-end evaluation on the just-completed mode first.
    """

    def __init__(
        self,
        change_freq: int = 1_000_000,
        atari_env_id: str | None = None,
        atari_game: str = "spaceinvaders",
        atari_start_mode: int = 0,
        atari_num_tasks: int | None = None,
        num_envs: int = 8,
        atari_num_envs: int | None = None,
        atari_base_frameskip: int | None = 4,
        atari_frame_skip: int = 4,
        atari_noop_max: int = 30,
        atari_eval_max_steps: int = 1000,
        seed: int | None = None,
        env_factory: Callable | None = None,
        *args,
        **kwargs,
    ):
        del args, kwargs
        game_key = str(atari_game).lower().replace("-", "").replace(" ", "")
        if atari_env_id is None:
            try:
                atari_env_id = ATARI_GAME_IDS[game_key]
            except KeyError as exc:
                raise ValueError(
                    f"Unknown Atari game '{atari_game}'. Choose 'spaceinvaders' "
                    "or 'freeway'."
                ) from exc
        if atari_env_id not in ATARI_TASKS:
            raise ValueError(
                f"Unknown Atari game '{atari_env_id}'. "
                f"Choose one of {sorted(ATARI_TASKS)}"
            )
        if atari_num_envs is not None:
            num_envs = int(atari_num_envs)
        if int(num_envs) <= 0:
            raise ValueError("num_envs must be positive")
        if int(change_freq) <= 0:
            raise ValueError("change_freq must be positive")
        if int(change_freq) % int(num_envs) != 0:
            raise ValueError(
                "change_freq must be divisible by num_envs so Atari task "
                "boundaries occur at an exact sample count"
            )
        if atari_base_frameskip is not None and int(atari_base_frameskip) <= 0:
            raise ValueError("atari_base_frameskip must be positive or None")
        if int(atari_frame_skip) <= 0:
            raise ValueError("atari_frame_skip must be positive")
        if int(atari_noop_max) <= 0:
            raise ValueError("atari_noop_max must be positive")
        if int(atari_eval_max_steps) <= 0:
            raise ValueError("atari_eval_max_steps must be positive")

        all_modes = ATARI_TASKS[atari_env_id]
        if int(atari_start_mode) not in all_modes:
            raise ValueError(
                f"atari_start_mode={atari_start_mode} is not valid for "
                f"{atari_env_id}; choose one of {list(all_modes)}"
            )
        start_index = all_modes.index(int(atari_start_mode))
        available_tasks = len(all_modes) - start_index
        if atari_num_tasks is None:
            atari_num_tasks = available_tasks
        if int(atari_num_tasks) <= 0 or int(atari_num_tasks) > available_tasks:
            raise ValueError(
                "atari_num_tasks must be positive and fit between the start "
                f"mode and the end of {atari_env_id}'s FAME sequence "
                f"(maximum {available_tasks})"
            )

        self.env_id = atari_env_id
        self.game = (
            "spaceinvaders" if atari_env_id == "ALE/SpaceInvaders-v5" else "freeway"
        )
        self.modes = all_modes[start_index : start_index + int(atari_num_tasks)]
        self.num_envs = int(num_envs)
        self.step_increment = self.num_envs
        self.change_freq = int(change_freq)
        self.base_frameskip = (
            None if atari_base_frameskip is None else int(atari_base_frameskip)
        )
        self.frame_skip = int(atari_frame_skip)
        self.noop_max = int(atari_noop_max)
        self.eval_max_steps = int(atari_eval_max_steps)
        self.seed = None if seed is None else int(seed)
        self._env_factory = env_factory or _default_env_factory

        self.timestep_counter = 0
        self.steps_in_task = 0
        self.task_index = 0
        self.task_counter = 1
        self._pending_task_switch = False
        self._task_boundary_emitted = False
        self._needs_seed = True
        self._closed = False

        self.env = self._make_vector_env(self.current_mode)
        if not isinstance(self.env.action_space, gym.spaces.Discrete):
            self.env.close()
            raise TypeError("The FAME Atari benchmark requires discrete actions")
        self._initial_action_count = int(self.env.action_space.n)
        self._initial_observation_shape = self.env.observation_space.shape
        print(f"TASK {self.task_counter}  Atari {self.current_task_name}")

    @property
    def current_mode(self) -> int:
        return int(self.modes[self.task_index])

    @property
    def current_task_name(self) -> str:
        return f"{self.env_id}:mode_{self.current_mode}"

    def current_task_metadata(self) -> dict:
        return {
            "task_id": self.task_counter,
            "task_name": self.current_task_name,
            "env_id": self.env_id,
            "mode": self.current_mode,
        }

    @property
    def action_space(self):
        return self.env.action_space

    @property
    def observation_space(self):
        return self.env.observation_space

    def _make_vector_env(self, mode: int):
        env_fns = [
            (
                lambda env_index=env_index: _make_wrapped_atari_env(
                    env_id=self.env_id,
                    mode=mode,
                    training=True,
                    env_index=env_index,
                    base_frameskip=self.base_frameskip,
                    frame_skip=self.frame_skip,
                    noop_max=self.noop_max,
                    env_factory=self._env_factory,
                )
            )
            for env_index in range(self.num_envs)
        ]
        return _SingleSpaceVectorAdapter(_make_sync_vector_env(env_fns))

    def _make_eval_env(self):
        return _make_wrapped_atari_env(
            env_id=self.env_id,
            mode=self.current_mode,
            training=False,
            env_index=0,
            base_frameskip=self.base_frameskip,
            frame_skip=self.frame_skip,
            noop_max=self.noop_max,
            env_factory=self._env_factory,
        )

    def _advance_task(self) -> None:
        if self.task_index + 1 >= len(self.modes):
            self._pending_task_switch = False
            return
        self.env.close()
        self.task_index += 1
        self.task_counter += 1
        self.steps_in_task = 0
        self.env = self._make_vector_env(self.current_mode)
        if (
            not isinstance(self.env.action_space, gym.spaces.Discrete)
            or int(self.env.action_space.n) != self._initial_action_count
        ):
            self.env.close()
            raise RuntimeError("Atari modes exposed different discrete action spaces")
        if self.env.observation_space.shape != self._initial_observation_shape:
            self.env.close()
            raise RuntimeError("Atari modes exposed different observation shapes")
        self._pending_task_switch = False
        self._task_boundary_emitted = False
        self._needs_seed = True
        print(f"TASK {self.task_counter}  Atari {self.current_task_name}")

    def reset(self, *, seed=None, options=None):
        if self._closed:
            raise RuntimeError("Cannot reset a closed AtariSequenceEnv")
        if self._pending_task_switch:
            self._advance_task()
        if seed is None and self._needs_seed:
            # FAME resets every mode with the same run seed; SyncVectorEnv then
            # deterministically assigns seed+i to its workers.
            seed = self.seed
        observation, info = self.env.reset(seed=seed, options=options)
        self._needs_seed = False
        return observation, info

    def step(self, actions):
        if self._closed:
            raise RuntimeError("Cannot step a closed AtariSequenceEnv")
        if self._pending_task_switch:
            raise RuntimeError(
                "Atari task switch is pending: call reset() after task-end "
                "evaluation before taking another step"
            )

        observation, reward, terminated, truncated, infos = self.env.step(actions)
        infos = _normalise_final_info(dict(infos))
        self.timestep_counter += self.step_increment
        self.steps_in_task += self.step_increment

        if not self._task_boundary_emitted and self.steps_in_task >= self.change_freq:
            completed = self.current_task_metadata()
            infos.update(
                {
                    "task_boundary": True,
                    "completed_task_id": completed["task_id"],
                    "completed_task_name": completed["task_name"],
                    "completed_env_id": completed["env_id"],
                    "completed_mode": completed["mode"],
                    "completed_task_samples": self.steps_in_task,
                }
            )
            # A training-budget boundary does not end the underlying episode.
            # Keep native done flags; task_boundary separately requests reset
            # and lets PPO bootstrap from this mode's final observation.
            self._pending_task_switch = self.task_index + 1 < len(self.modes)
            self._task_boundary_emitted = True

        return observation, reward, terminated, truncated, infos

    def evaluate_agent(self, agent, num_eval_episodes: int = 10):
        """Evaluate raw returns with FAME's evaluation preprocessing.

        Evaluation keeps MaxAndSkip/resize/grayscale/frame-stack, while
        deliberately excluding random no-ops, episodic lives, FIRE reset, and
        reward clipping, matching ``FAME-main/Atari/test_agent.py``.
        """
        if int(num_eval_episodes) <= 0:
            raise ValueError("num_eval_episodes must be positive")

        test_env = self._make_eval_env()
        episodic_returns: list[float] = []
        episode_steps: list[int] = []
        agent.eval()
        try:
            for _ in range(int(num_eval_episodes)):
                observation, _ = test_env.reset(seed=self.seed)
                episode_return = 0.0
                for step_index in range(1, self.eval_max_steps + 1):
                    action = np.asarray(agent.act(observation))
                    if action.size != 1:
                        raise ValueError(
                            "Atari evaluation expects one discrete action, got "
                            f"shape {action.shape}"
                        )
                    observation, reward, terminated, truncated, _ = test_env.step(
                        int(action.reshape(-1)[0])
                    )
                    episode_return += float(reward)
                    if bool(terminated or truncated):
                        episodic_returns.append(episode_return)
                        episode_steps.append(step_index)
                        break
                else:
                    raise RuntimeError(
                        "Atari evaluation episode exceeded "
                        f"atari_eval_max_steps={self.eval_max_steps}"
                    )
        finally:
            agent.train()
            test_env.close()

        return {
            "episodic_returns": episodic_returns,
            "episode_steps": episode_steps,
        }

    def close(self):
        if not self._closed:
            self.env.close()
            self._closed = True
