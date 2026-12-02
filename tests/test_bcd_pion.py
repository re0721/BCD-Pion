"""Numerical and PPO regression checks for BCD-Pion."""
import copy
import json
from collections import OrderedDict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import gymnasium as gym
import numpy as np
import torch
from torch import nn

from bcd_pion import (BCDLinear, BCDPion, _rotate, _sqrtm_psd,
                      convert_hidden_to_bcd, build_bcd_pion_optimizer)


def layer(in_features=5, out_features=5, couple=True):
    return BCDLinear(in_features, out_features, couple=couple, dtype=torch.float64)


def optimizer(m, **kwargs):
    return BCDPion([m], [m.bias], **kwargs)


class BCDNumerics(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)
        torch.set_num_threads(1)

    def test_conversion_selects_square_weights_with_unit_spectrum(self):
        network = nn.Sequential(OrderedDict([
            ('linear_1', nn.Linear(7, 5)), ('tanh', nn.Tanh()),
            ('linear_2', nn.Linear(5, 5)), ('linear_output', nn.Linear(5, 5))])).double()
        biases = {name: module.bias.detach().clone()
                  for name, module in network.named_children() if isinstance(module, nn.Linear)}
        with torch.no_grad():
            network.linear_1.weight.mul_(20)
            network.linear_2.weight.mul_(0.01)
        input_layer = network.linear_1
        input_weight = input_layer.weight.detach().clone()
        names = convert_hidden_to_bcd(network)
        self.assertEqual(names, ['linear_2', 'linear_output'])
        self.assertIs(network.linear_1, input_layer)
        torch.testing.assert_close(network.linear_1.weight, input_weight, atol=0, rtol=0)
        self.assertIsInstance(network.linear_output, BCDLinear)
        self.assertEqual(network.linear_2.u.dtype, torch.float64)
        for name in names:
            module = getattr(network, name)
            torch.testing.assert_close(torch.linalg.svdvals(module.weight),
                                       torch.ones(5, dtype=torch.float64), atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(module.s, torch.ones_like(module.s), atol=0, rtol=0)
            torch.testing.assert_close(module.R, torch.zeros_like(module.R), atol=0, rtol=0)
            torch.testing.assert_close(module.bias, biases[name], atol=0, rtol=0)
        self.assertEqual(network.linear_2.R.shape, (3, 2))

        network = nn.Sequential(OrderedDict([
            ('linear_1', nn.Linear(5, 5)), ('linear_output', nn.Linear(5, 2))]))
        head = network.linear_output
        self.assertEqual(convert_hidden_to_bcd(network), ['linear_1'])
        self.assertIsInstance(network.linear_1, BCDLinear)
        self.assertIs(network.linear_output, head)

    def test_conversion_preserves_frozen_parameters_and_mode(self):
        network = nn.Sequential(OrderedDict([('hidden', nn.Linear(3, 3))])).double().eval()
        network.hidden.weight.requires_grad_(False)
        network.hidden.bias.requires_grad_(False)
        convert_hidden_to_bcd(network)
        self.assertIsInstance(network.hidden, BCDLinear)
        self.assertFalse(network.hidden.training)
        self.assertTrue(all(not p.requires_grad for p in network.parameters()))

    def test_optimizer_construction_and_frozen_step_preserve_parameters(self):
        m = layer(3, 3)
        with torch.no_grad():
            m.s.copy_(torch.tensor([0.01, 1.0, 5.0], dtype=torch.float64))
        m.requires_grad_(False)
        before = copy.deepcopy(m.state_dict())
        opt = optimizer(m, spectrum_every=1, couple_every=1)
        opt.step()
        for name, value in m.state_dict().items():
            torch.testing.assert_close(value, before[name], atol=0, rtol=0)

    def test_generators_match_dense_gradient_for_coupled_rectangles(self):
        for di, do in ((5, 5), (9, 5), (5, 9)):
            m = layer(di, do)
            with torch.no_grad():
                m.R.normal_(std=0.05)
                m.s.uniform_(0.5, 1.5)
            w = m.weight
            w.retain_grad()
            (w * torch.randn_like(w)).sum().backward()
            aout = m.u @ m.u.grad.T - m.u.grad @ m.u.T
            ain = m.v.grad @ m.v.T - m.v @ m.v.grad.T
            torch.testing.assert_close(aout, w @ w.grad.T - w.grad @ w.T)
            torch.testing.assert_close(ain, w.grad.T @ w - w.T @ w.grad)

    def test_rotation_matches_dense_taylor2_all_modes(self):
        for mode, step in (('left_only', 1), ('right_only', 1),
                           ('bilateral', 1), ('alternate', 1), ('alternate', 2)):
            m = layer(5, 7)
            opt = optimizer(m, lr=0.01, mode=mode, spectrum_every=100, couple_every=100)
            opt.param_groups[0]['step'] = step-1
            w = m.weight
            w.retain_grad()
            (w*torch.randn_like(w)).sum().backward()
            out, inp = opt._active_sides(mode, step)
            ao = w @ w.grad.T - w.grad @ w.T
            ai = w.grad.T @ w - w.T @ w.grad
            tangent = torch.zeros_like(w)
            if out:
                tangent += ao @ w
            if inp:
                tangent += w @ ai
            eta = 0.01*0.2*np.sqrt(w.numel())/(tangent.norm()+1e-12)
            expected = w.detach()
            if out:
                ho = eta*ao
                eo = torch.eye(ao.shape[0], dtype=ao.dtype)+ho+0.5*ho@ho
                expected = eo @ expected
            if inp:
                hi = eta*ai
                ei = torch.eye(ai.shape[0], dtype=ai.dtype)+hi+0.5*hi@hi
                expected = expected @ ei
            opt.step()
            torch.testing.assert_close(m.weight, expected, rtol=1e-10, atol=1e-10)

    def test_factored_taylor2_matches_ambient_polynomial(self):
        m = layer(3, 19)
        grad = torch.randn_like(m.u)
        skew = m.u @ grad.T - grad @ m.u.T
        h = 0.07*skew
        dense = torch.eye(19, dtype=h.dtype)+h+0.5*h@h
        torch.testing.assert_close(_rotate(m.u, grad, 0.07), dense @ m.u,
                                   rtol=1e-11, atol=1e-11)

    def test_rms_targets_physical_weight_first_order_update(self):
        for mode, step in (('left_only', 1), ('right_only', 1),
                           ('bilateral', 1), ('alternate', 1), ('alternate', 2)):
            with self.subTest(mode=mode, step=step):
                m = layer(5, 7)
                with torch.no_grad():
                    m.R.normal_(std=0.08)
                    m.s.uniform_(0.6, 1.6)
                w = m.weight
                w.retain_grad()
                (w*torch.randn_like(w)).sum().backward()
                opt = optimizer(m, lr=0.02, rms_constant=0.2,
                                mode=mode, spectrum_every=100, couple_every=100)
                opt.param_groups[0]['step'] = step-1
                out, inp = opt._active_sides(mode, step)
                ao = w @ w.grad.T - w.grad @ w.T
                ai = w.grad.T @ w - w.T @ w.grad
                tangent = torch.zeros_like(w)
                if out:
                    tangent += ao @ w
                if inp:
                    tangent += w @ ai
                eta = 0.02*0.2*np.sqrt(w.numel())/(tangent.norm()+1e-12)
                normalized = eta*tangent
                self.assertAlmostEqual(normalized.square().mean().sqrt().item(), 0.02*0.2, places=12)
                expected = w.detach()
                if out:
                    ho = eta*ao
                    expected = (torch.eye(7, dtype=ho.dtype)+ho+0.5*ho@ho) @ expected
                if inp:
                    hi = eta*ai
                    expected = expected @ (torch.eye(5, dtype=hi.dtype)+hi+0.5*hi@hi)
                opt.step()
                torch.testing.assert_close(m.weight, expected, rtol=1e-11, atol=1e-11)

    def test_rms_cancels_common_gradient_scale(self):
        original = layer(5, 7)
        with torch.no_grad():
            original.R.normal_(std=0.08)
        target = torch.randn_like(original.weight)
        weights = []
        for scale in (0.01, 1.0, 100.0):
            m = copy.deepcopy(original)
            opt = optimizer(m, lr=0.02, mode='bilateral',
                            spectrum_every=100, couple_every=100)
            (scale*m.weight*target).sum().backward()
            opt.step()
            weights.append(m.weight.detach())
        for weight in weights[1:]:
            torch.testing.assert_close(weight, weights[0], rtol=1e-11, atol=1e-11)

    def test_spectrum_gradient_is_current_coupled_chain_rule(self):
        m = layer(5, 7)
        with torch.no_grad():
            m.R.normal_(std=0.08)
            m.u.mul_(1.05)
            m.v.mul_(0.97)
        g = torch.randn_like(m.weight)
        (m.weight*g).sum().backward()
        expected_gradient = torch.diag(m._effective_u().T @ g @ m.v)
        torch.testing.assert_close(m.s.grad, expected_gradient, atol=1e-12, rtol=1e-12)
        expected_s = (m.s-0.03*expected_gradient).clamp(0.1, 4.0)
        opt = optimizer(m, lr=0, spectrum_lr=0.03, couple_lr=0,
                        spectrum_every=1, couple_every=1)
        opt.step()
        torch.testing.assert_close(m.s, expected_s, atol=1e-12, rtol=1e-12)

    def test_zero_rotation_tangent_stays_stationary(self):
        m = layer(4, 4, couple=False)
        with torch.no_grad():
            m.u.copy_(torch.eye(4))
            m.v.copy_(torch.eye(4))
        opt = optimizer(m, lr=0.1, mode='bilateral', spectrum_every=100)
        m.weight.square().sum().backward()
        before = m.weight.detach().clone()
        opt.step()
        torch.testing.assert_close(m.weight, before, atol=0, rtol=0)

    def test_backward_accumulation_and_gradient_clear(self):
        m = layer(4, 4)
        combined = copy.deepcopy(m)
        opt = optimizer(m, lr=0.02, mode='bilateral', spectrum_every=1, couple_every=1)
        ref = optimizer(combined, lr=0.02, mode='bilateral', spectrum_every=1, couple_every=1)
        x1, x2 = [torch.randn(8, 4, dtype=torch.float64) for _ in range(2)]
        m(x1).square().mean().backward()
        m(x2).sin().mean().backward()
        (combined(x1).square().mean()+combined(x2).sin().mean()).backward()
        opt.step()
        ref.step()
        for p, q in zip(m.parameters(), combined.parameters()):
            torch.testing.assert_close(p, q)
        opt.zero_grad()
        before = copy.deepcopy(m.state_dict())
        opt.step()
        for name, value in m.state_dict().items():
            torch.testing.assert_close(value, before[name], atol=0, rtol=0)

    def test_spectrum_and_coupling_schedules(self):
        m = layer(4, 4)
        opt = optimizer(m, lr=0, spectrum_lr=0.1, spectrum_every=2,
                        couple_lr=0.1, couple_every=3, rho_max=0.7,
                        sigma_min=0.2, sigma_max=2.5)
        for step in range(1, 7):
            opt.zero_grad()
            m.s.grad = torch.full_like(m.s, 100)
            m.R.grad = torch.full_like(m.R, -100)
            before_s, before_r = m.s.clone(), m.R.clone()
            opt.step()
            if step % 2:
                torch.testing.assert_close(m.s, before_s)
            else:
                torch.testing.assert_close(m.s, torch.full_like(m.s, 0.2))
            if step % 3:
                torch.testing.assert_close(m.R, before_r)
            self.assertLessEqual(torch.linalg.svdvals(m.R).max().item(), 0.700000000001)

    def test_checkpoint_continues_same_schedule_and_adam(self):
        m = layer(4, 4)
        opt = optimizer(m, lr=0.005, spectrum_every=3, couple_every=2)
        x = torch.randn(8, 4, dtype=torch.float64)
        def update(model, optim):
            optim.zero_grad()
            model(x).square().mean().backward()
            optim.step()
        for _ in range(5):
            update(m, opt)
        restored = copy.deepcopy(m)
        loaded = optimizer(restored)
        loaded.load_state_dict(copy.deepcopy(opt.state_dict()))
        for _ in range(6):
            update(m, opt)
            update(restored, loaded)
        for p, q in zip(m.parameters(), restored.parameters()):
            torch.testing.assert_close(p, q, rtol=0, atol=0)
        self.assertEqual(opt.param_groups[0]['step'], loaded.param_groups[0]['step'])

    def test_adam_matches_torch(self):
        m = layer(3, 3)
        opt = optimizer(m, lr=0.01, adam_eps=1e-5)
        p = nn.Parameter(m.bias.detach().clone())
        ref = torch.optim.Adam([p], lr=0.01, eps=1e-5)
        for _ in range(7):
            grad = torch.randn_like(p)
            m.bias.grad = grad.clone()
            p.grad = grad.clone()
            opt.step()
            ref.step()
        torch.testing.assert_close(m.bias, p, atol=1e-14, rtol=1e-14)

    def test_refresh_uses_updated_coordinates_for_each_gradient(self):
        m = layer(4, 4)
        reference = copy.deepcopy(m)
        opt = optimizer(m, lr=0.02, spectrum_lr=0.03, couple_lr=0.04,
                        spectrum_every=1, couple_every=1)
        target = torch.randn(4, 4, dtype=torch.float64)
        visited = []
        def backward():
            opt.zero_grad()
            loss = (m.weight-target).square().sum()
            loss.backward()
            return loss
        backward()
        def refresh():
            visited.append((m.u.detach().clone(), m.v.detach().clone(),
                            m.R.detach().clone(), m.s.detach().clone()))
            return backward()
        opt.step(refresh=refresh)
        self.assertEqual(len(visited), 2)
        torch.testing.assert_close(visited[0][0], visited[1][0])
        torch.testing.assert_close(visited[0][1], visited[1][1])
        self.assertGreater((visited[1][2]-visited[0][2]).norm().item(), 0)
        with torch.no_grad():
            reference.u.copy_(visited[0][0])
            reference.v.copy_(visited[0][1])
        (reference.weight-target).square().sum().backward()
        expected_r = reference.R-0.04*reference.R.grad
        norm = torch.linalg.svdvals(expected_r).max()
        if norm > 0.7:
            expected_r = expected_r*(0.7/norm)
        torch.testing.assert_close(m.R, expected_r)
        reference.zero_grad()
        with torch.no_grad():
            reference.R.copy_(expected_r)
        (reference.weight-target).square().sum().backward()
        torch.testing.assert_close(m.s, (reference.s-0.03*reference.s.grad).clamp(0.1,4.0))

    def test_layer_coupling_gradient_matches_finite_difference(self):
        m = layer(5, 7)
        target = torch.randn(7, 5, dtype=torch.float64)
        with torch.no_grad():
            m.R.normal_(std=0.08)
        loss = (m.weight*target).sum()
        loss.backward()
        gradient = m.R.grad.detach().clone()
        for i in range(m.R.numel()):
            with torch.no_grad():
                m.R.view(-1)[i] += 1e-6
                plus = (m.weight*target).sum().item()
                m.R.view(-1)[i] -= 2e-6
                minus = (m.weight*target).sum().item()
                m.R.view(-1)[i] += 1e-6
            self.assertAlmostEqual(gradient.view(-1)[i].item(), (plus-minus)/2e-6, places=7)

    def test_sqrt_gradient_matches_finite_differences_and_zero(self):
        for amplitude in (0.0, 0.15):
            r = (torch.randn(3, 2, dtype=torch.float64)*amplitude).requires_grad_()
            probe = torch.randn(2, 2, dtype=torch.float64)
            def objective(value):
                return (_sqrtm_psd(torch.eye(2)-value.T@value)*probe).sum()
            analytical = torch.autograd.grad(objective(r), r)[0]
            for i in range(r.numel()):
                plus, minus = r.detach().clone(), r.detach().clone()
                plus.view(-1)[i] += 1e-6
                minus.view(-1)[i] -= 1e-6
                numerical = (objective(plus)-objective(minus))/2e-6
                torch.testing.assert_close(analytical.view(-1)[i], numerical,
                                           rtol=1e-5, atol=1e-8)

    def test_nonzero_coupling_bounds_actual_singular_values(self):
        m = layer(4, 4)
        with torch.no_grad():
            m.R.copy_(0.7*torch.eye(2, dtype=torch.float64))
            m.s.fill_(0.2)
        actual = torch.linalg.svdvals(m.weight)
        self.assertAlmostEqual(actual.min().item(), 0.2*np.sqrt(0.3), places=12)
        self.assertAlmostEqual(actual.max().item(), 0.2*np.sqrt(1.7), places=12)
        self.assertLess(actual.min().item(), 0.2)

    def test_taylor2_orthogonality_error_matches_fourth_order_identity(self):
        basis = torch.eye(2, dtype=torch.float64)
        gradient = torch.tensor([[0., 1.], [-1., 0.]], dtype=torch.float64)
        skew = basis @ gradient.T-gradient @ basis.T
        h = 0.1*skew
        updated = _rotate(basis, gradient, 0.1)
        expected_gram = torch.eye(2, dtype=h.dtype)+0.25*torch.linalg.matrix_power(h, 4)
        torch.testing.assert_close(updated.T@updated, expected_gram, atol=1e-14, rtol=1e-14)
        self.assertGreater((updated.T@updated-basis).norm().item(), 0)


class PPOIntegration(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(9)

    def test_existing_optimizer_training_paths_after_cleanup(self):
        from agent import PPO_Agent
        env = SimpleNamespace(env=SimpleNamespace(
            observation_space=gym.spaces.Box(-1,1,(7,),dtype=np.float32),
            action_space=gym.spaces.Box(-1,1,(2,),dtype=np.float32)))
        for method in ('vanilla', 'pion', 'cayley', 'adam_rms', 'hyperball'):
            with self.subTest(method=method):
                options = {} if method == 'vanilla' else {method: True}
                agent = PPO_Agent(env, 'cpu', net_width=5, num_minibatches=2,
                                  minibatch_size=8, update_epochs=1, seed=9, **options)
                rng = np.random.default_rng(9)
                obs = rng.uniform(-1,1,7).astype(np.float32)
                for _ in range(16):
                    action = agent.act(obs)
                    next_obs = rng.uniform(-1,1,7).astype(np.float32)
                    agent.update(obs, next_obs, action, -float(np.square(action).sum()),
                                 False, False, {})
                    obs = next_obs
                self.assertTrue(all(torch.isfinite(p).all() for p in agent.agent_networks.parameters()))
                logs = agent.get_log_quantities()
                self.assertEqual(len(logs['critic_param_singular_values']), 3)

    def test_two_task_ppo_and_recorded_physical_weights(self):
        from agent import PPO_Agent
        from plasticity import PlasticityRecorder, _parameters, run_metadata
        env = SimpleNamespace(env=SimpleNamespace(
            observation_space=gym.spaces.Box(-1,1,(7,),dtype=np.float32),
            action_space=gym.spaces.Box(-1,1,(2,),dtype=np.float32)))
        agent = PPO_Agent(env, 'cpu', bcd_pion=True, net_width=5,
                          num_minibatches=2, minibatch_size=8, update_epochs=2,
                          bcd_spectrum_every=2, bcd_couple_every=3, seed=9)
        converted = [name for name, module in agent.agent_networks.named_modules()
                     if isinstance(module, BCDLinear)]
        self.assertEqual(sorted(converted), ['actor_mean.linear_2', 'critic.linear_2'])
        args = SimpleNamespace(env='metaworld_synthetic_test', algorithm='bcdpion', repeat_idx=0)
        run = run_metadata(args, run_seed=9, experiment_id='test', experiment_label='test')
        with TemporaryDirectory() as output:
            recorder = PlasticityRecorder(agent, output, run, interval=16, sample_size=8)
            rng = np.random.default_rng(9)
            observation = rng.uniform(-1,1,7).astype(np.float32)
            for step in range(64):
                metadata = dict(task_id=step//32+1, task_name=f'task_{step//32+1}')
                recorder.before_transition(metadata, step)
                action = agent.act(observation)
                next_obs = rng.uniform(-1,1,7).astype(np.float32)
                boundary = step == 31
                reward = float(-np.square(action-(0.3 if step<32 else -0.3)).sum())
                agent.update(observation, next_obs, action, reward, boundary, False,
                             dict(task_boundary=boundary))
                recorder.after_transition(step+1)
                observation = next_obs
            logged = agent.get_log_quantities()
            self.assertEqual(len(logged['actor_param_singular_values']), 3)
            self.assertEqual(len(logged['critic_matrix_stable_rank']), 3)
            self.assertEqual(logged['bcd_gradient_coordinates'], 'trainable_factors_and_Adam_parameters')
            physical = _parameters(agent)
            self.assertIn('critic.linear_2.weight', physical)
            self.assertNotIn('critic.linear_2.u', physical)
            with np.load(Path(output)/'step_000000000064.npz') as saved:
                metadata = json.loads(str(saved['metadata_json']))
            weight_layers = [item for item in metadata['layers'] if item['kind']=='weight']
            self.assertEqual(len(weight_layers), 6)
            self.assertEqual(metadata['optimizer_step_count'], 16)
            self.assertTrue(all(torch.isfinite(p).all() for p in agent.agent_networks.parameters()))
            self.assertTrue(any(m.R.norm()>0 for m in agent.agent_networks.modules()
                                if isinstance(m, BCDLinear)))


if __name__ == '__main__':
    unittest.main(verbosity=2)
