import unittest

import torch
from flow_matching.solver.ar_ode_solver import ARSolver

# Mock velocity model that mimics the ARDiT interface
class MockVelocityModel:
    """Mock velocity model that provides the interface expected by ARSolver."""

    def __init__(self):
        pass

    def patchify(self, x):
        """Convert input to patches - for testing, we'll just return the input."""
        return x

    def unpatchify(self, x):
        """Convert patches back to original format - for testing, we'll just return the input."""
        return x

    def get_shuffled_indexes(self, size, dim, device):
        """Return identity indices (no shuffling for testing)."""
        return torch.arange(size[1], device=device).expand(size[0], size[1])

    def __call__(self, x, t, **extras):
        """The actual velocity function - simple linear function for testing."""
        return 2 * t.unsqueeze(-1).expand_as(x)


class TestARSolver(unittest.TestCase):
    def test_euler_method_basic(self):
        """Test that Euler method works without errors."""
        mock_model = MockVelocityModel()
        ar_solver = ARSolver(velocity_model=mock_model)

        x_init = torch.zeros(1, 4, 2)
        step_size = 0.1

        result = ar_solver.sample(
            x_init, step_size=step_size, method="euler", strategy="flow"
        )

        # Check that we get a result with the right shape
        self.assertEqual(result.shape, x_init.shape)
        # Check that the result is not all zeros (integration should change the values)
        self.assertFalse(torch.allclose(result, x_init, atol=1e-6))

    def test_midpoint_method_basic(self):
        """Test that Midpoint method works without errors."""
        mock_model = MockVelocityModel()
        ar_solver = ARSolver(velocity_model=mock_model)

        x_init = torch.zeros(1, 4, 2)
        step_size = 0.1

        result = ar_solver.sample(
            x_init, step_size=step_size, method="midpoint", strategy="flow"
        )

        # Check that we get a result with the right shape
        self.assertEqual(result.shape, x_init.shape)
        # Check that the result is not all zeros (integration should change the values)
        self.assertFalse(torch.allclose(result, x_init, atol=1e-6))

    def test_flow_strategy(self):
        """Test that flow strategy works without errors."""
        mock_model = MockVelocityModel()
        ar_solver = ARSolver(velocity_model=mock_model)

        x_init = torch.zeros(1, 4, 2)
        step_size = 0.1

        result = ar_solver.sample(
            x_init, step_size=step_size, method="euler", strategy="flow"
        )

        # Check that we get a result with the right shape
        self.assertEqual(result.shape, x_init.shape)

    def test_step_size_validation(self):
        """Test that invalid step sizes raise appropriate errors."""
        mock_model = MockVelocityModel()
        ar_solver = ARSolver(velocity_model=mock_model)

        x_init = torch.zeros(1, 4, 2)

        # Test negative step size
        with self.assertRaises(AssertionError):
            ar_solver.sample(x_init, step_size=-0.1, method="euler")

        # Test step size > 1
        with self.assertRaises(AssertionError):
            ar_solver.sample(x_init, step_size=1.5, method="euler")

    def test_invalid_method(self):
        """Test that invalid integration methods raise appropriate errors."""
        mock_model = MockVelocityModel()
        ar_solver = ARSolver(velocity_model=mock_model)

        x_init = torch.zeros(1, 4, 2)

        # Test invalid method
        with self.assertRaises(ValueError):
            ar_solver.sample(x_init, step_size=0.1, method="invalid_method")

    def test_different_step_sizes(self):
        """Test that different step sizes produce different results."""
        mock_model = MockVelocityModel()
        ar_solver = ARSolver(velocity_model=mock_model)

        x_init = torch.zeros(1, 4, 2)

        # Test with different step sizes
        step_sizes = [0.1, 0.2, 0.5]
        results = []

        for step_size in step_sizes:
            result = ar_solver.sample(
                x_init, step_size=step_size, method="euler", strategy="flow"
            )
            results.append(result)
            # Check that we get a result with the right shape
            self.assertEqual(result.shape, x_init.shape)

        # All results should be different (due to different step sizes)
        for i in range(len(results)):
            for j in range(i + 1, len(results)):
                self.assertFalse(torch.allclose(results[i], results[j], atol=1e-6))

    def test_euler_vs_midpoint_difference(self):
        """Test that Euler and Midpoint methods produce different results."""
        mock_model = MockVelocityModel()
        ar_solver = ARSolver(velocity_model=mock_model)

        x_init = torch.zeros(1, 4, 2)
        step_size = 0.1

        # Test both methods
        result_euler = ar_solver.sample(
            x_init, step_size=step_size, method="euler", strategy="flow"
        )

        result_midpoint = ar_solver.sample(
            x_init, step_size=step_size, method="midpoint", strategy="flow"
        )

        # Both should have correct shape
        self.assertEqual(result_euler.shape, x_init.shape)
        self.assertEqual(result_midpoint.shape, x_init.shape)

        # They should produce different results (different numerical methods)
        self.assertFalse(torch.allclose(result_euler, result_midpoint, atol=1e-6))

    def test_velocity_model_interface(self):
        """Test that the velocity model interface works correctly."""
        mock_model = MockVelocityModel()
        ar_solver = ARSolver(velocity_model=mock_model)

        # Test that the velocity model is called correctly
        x = torch.zeros(1, 4, 2)
        t = torch.ones(1, 4) * 0.5

        # This should not raise an error
        velocity = mock_model(x, t)

        # Check that velocity has the right shape
        self.assertEqual(velocity.shape, x.shape)


if __name__ == "__main__":
    unittest.main()
