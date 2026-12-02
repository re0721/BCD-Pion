"""Real MetaWorld v3 task switches, PPO updates and physical diagnostics."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np
import torch

from agent import PPO_Agent
from bcd_pion import BCDLinear
from envs.metaworld_env import MetaWorldSingleEnvSequence
from plasticity import PlasticityRecorder, run_metadata


torch.set_num_threads(1)
env = MetaWorldSingleEnvSequence(change_freq=32, env_sequence='set1', seed=3,
                                  reset_obs_stats=True)
agent = PPO_Agent(env, 'cpu', bcd_pion=True, net_width=5, seed=3,
                  num_minibatches=2, minibatch_size=8, update_epochs=2,
                  bcd_spectrum_every=2, bcd_couple_every=3,
                  bcd_spectrum_lr=0.0002, bcd_couple_lr=0.0002)
args = SimpleNamespace(env='metaworld_sequence_set1', algorithm='bcdpion', repeat_idx=0)
run = run_metadata(args, run_seed=3, experiment_id='review_real', experiment_label='review_real')
observation, _ = env.reset()
tasks = [env.base_task_name]
with TemporaryDirectory() as output:
    recorder = PlasticityRecorder(agent, output, run, interval=16, sample_size=8)
    for step in range(96):
        metadata = dict(task_id=env.task_counter, task_name=env.base_task_name)
        recorder.before_transition(metadata, step, env)
        action = agent.act(observation)
        next_obs, reward, terminated, truncated, info = env.step(action)
        agent.update(observation, next_obs, action, reward, terminated, truncated, info)
        recorder.after_transition(step+1, env)
        if (step+1) % 32 == 0:
            assert env.task_counter == metadata['task_id']+1
            assert env.obs_count == 1e-4
            assert env.eval_success_history == []
            tasks.append(env.base_task_name)
        observation = next_obs
        if terminated or truncated:
            observation, _ = env.reset()
    with np.load(Path(output)/'step_000000000096.npz') as saved:
        result = json.loads(str(saved['metadata_json']))
    weights = [item for item in result['layers'] if item['kind']=='weight']
    assert len(weights) == 6
    assert result['optimizer_step_count'] == 24
    assert all(torch.isfinite(p).all() for p in agent.agent_networks.parameters())
    # One completed evaluation cannot satisfy the specified five-evaluation rule.
    env.change_when_solved = True
    evaluation = env.evaluate_agent(agent, num_eval_episodes=1)
    assert len(env.eval_success_history) == 1
    assert env._change_task_next_step is False
    matrices = [m for m in agent.agent_networks.modules() if isinstance(m, BCDLinear)]
    output = dict(
        environment_steps=96, task_switches=3, tasks=tasks,
        optimizer_steps=result['optimizer_step_count'], recorded_weight_layers=len(weights),
        finite_parameters=True,
        max_coupling_norm=max(torch.linalg.svdvals(m.R).max().item() for m in matrices),
        max_basis_gram_error=max((basis.T@basis-torch.eye(basis.shape[1])).norm().item()
                                for m in matrices for basis in (m.u,m.v)),
        evaluation_episode_returns=[float(value) for value in evaluation['episodic_returns']],
        change_when_solved_waits_for_five_evaluations=True,
        observation_count_reset_at_each_switch=True,
    )
    print(json.dumps(output, indent=2))
env.env.close()
