import itertools
import unittest

import numpy as np

from tools.record_rl1168.features import RouteFeatures, shaped_reward


class ContractTests(unittest.TestCase):
    def state(self, x=0, clock=0):
        state = np.zeros(22, dtype=np.float32)
        state[0] = clock
        state[1:10] = np.eye(3).reshape(-1)
        state[10] = x / 1000
        return state

    def test_clock_is_not_a_policy_input(self):
        route = np.array([[x, 0, 0] for x in range(140)])
        a = RouteFeatures(route).observe(self.state(clock=0))[0]
        b = RouteFeatures(route).observe(self.state(clock=20))[0]
        np.testing.assert_array_equal(a, b)
        assert a.shape == (47,)

    def test_unavailable_filtered_steering_cannot_leak_into_policy(self):
        route = np.array([[x, 0, 0] for x in range(140)])
        a = self.state()
        b = self.state()
        b[-1] = 0.75
        np.testing.assert_array_equal(
            RouteFeatures(route).observe(a)[0], RouteFeatures(route).observe(b)[0]
        )

    def test_complete_lap_return_rewards_time_not_reference_length(self):
        for positions in ([0, 1, 2, 3], [0, 2, 1, 3]):
            rewards = [
                shaped_reward(a, b, goal=i == 2)
                for i, (a, b) in enumerate(itertools.pairwise(positions))
            ]
            self.assertAlmostEqual(sum(rewards), 100 - 0.03)


if __name__ == "__main__":
    unittest.main()
