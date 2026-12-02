"""Check custom wrapper behavior against Gymnasium statistics and repo policy."""
import inspect
import unittest
import numpy as np
from gymnasium.wrappers.utils import RunningMeanStd
from envs.metaworld_env import MetaWorldSingleEnvSequence


class MetaWorldProtocol(unittest.TestCase):
    def test_straight_statistics_match_gymnasium_running_mean_std(self):
        wrapper = object.__new__(MetaWorldSingleEnvSequence)
        wrapper.normalize_obs = 'straight'
        wrapper.obs_mean = np.zeros(2, dtype=np.float64)
        wrapper.obs_var = np.ones(2, dtype=np.float64)
        wrapper.obs_count = 1e-4
        reference = RunningMeanStd(shape=(2,))
        for observation in (np.array([3., -2.]), np.array([1., 4.]), np.array([-5., 6.])):
            wrapper._update_obs_statistics(observation)
            reference.update(observation[None, :])
            np.testing.assert_allclose(wrapper.obs_mean, reference.mean, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(wrapper.obs_var, reference.var, rtol=1e-12, atol=1e-12)
            self.assertAlmostEqual(wrapper.obs_count, reference.count, places=12)

    def test_original_custom_success_threshold_is_preserved(self):
        wrapper = object.__new__(MetaWorldSingleEnvSequence)
        for history, expected in (([1.]*4, False), ([0.8]*5, True),
                                  ([0.79]+[1.]*4, False), ([0.799]*5, True)):
            wrapper.eval_success_history = history
            self.assertEqual(wrapper._check_solved_task(), expected)

    def test_optional_custom_protocols_remain_disabled_by_default(self):
        signature = inspect.signature(MetaWorldSingleEnvSequence)
        self.assertIs(signature.parameters['reset_obs_stats'].default, False)
        self.assertIs(signature.parameters['change_when_solved'].default, False)
