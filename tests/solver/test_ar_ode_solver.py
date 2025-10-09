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

    def test_grid_constructor_basic(self):
        """Test that _grid_constructor creates correct time grids."""
        device = torch.device("cpu")

        # Test with step_size = 0.1 (should create 10 intervals)
        step_size = 0.1
        t_values, dt = ARSolver._grid_constructor(step_size, device)

        # Check that dt matches the input step_size
        self.assertAlmostEqual(dt.item(), step_size, places=6)

        # Check that the grid starts at 0 and ends at 1
        self.assertAlmostEqual(t_values[0].item(), 0.0, places=6)
        self.assertAlmostEqual(t_values[-1].item(), 1.0, places=6)

        # Check the number of points: for step_size=0.1, we expect 10 points
        # (which gives 9 intervals, but the constructor uses linspace with num_steps points)
        expected_num_points = int(1 / step_size)
        self.assertEqual(len(t_values), expected_num_points)

    def test_grid_constructor_step_sizes(self):
        """Test _grid_constructor with various step sizes."""
        device = torch.device("cpu")

        test_cases = [
            (0.1, 10),  # step_size=0.1 -> 10 points
            (0.2, 5),  # step_size=0.2 -> 5 points
            (0.25, 4),  # step_size=0.25 -> 4 points
            (0.5, 2),  # step_size=0.5 -> 2 points
            (1.0, 1),  # step_size=1.0 -> 1 point
        ]

        for step_size, expected_points in test_cases:
            with self.subTest(step_size=step_size):
                t_values, dt = ARSolver._grid_constructor(step_size, device)

                # Check number of points
                self.assertEqual(len(t_values), expected_points)

                # Check start and end
                self.assertAlmostEqual(t_values[0].item(), 0.0, places=6)
                self.assertAlmostEqual(t_values[-1].item(), 1.0, places=6)

                # Check that dt is correct
                self.assertAlmostEqual(dt.item(), step_size, places=6)

    def test_grid_constructor_spacing(self):
        """Test that _grid_constructor creates evenly spaced grids."""
        device = torch.device("cpu")

        step_size = 0.1
        t_values, dt = ARSolver._grid_constructor(step_size, device)

        # Calculate actual spacing between consecutive points
        if len(t_values) > 1:
            actual_spacings = t_values[1:] - t_values[:-1]

            # All spacings should be approximately equal
            mean_spacing = actual_spacings.mean()
            for spacing in actual_spacings:
                self.assertAlmostEqual(spacing.item(), mean_spacing.item(), places=6)

    def test_grid_constructor_non_integer_steps(self):
        """Test _grid_constructor with step sizes that don't divide 1 evenly."""
        device = torch.device("cpu")

        # Test with step_size = 0.15 (1/0.15 = 6.666... is not an integer)
        step_size = 0.15

        # This should trigger the warning path and adjust the step size
        import warnings

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            t_values, dt = ARSolver._grid_constructor(step_size, device)

            # Check that warnings were raised
            self.assertGreater(len(w), 0)

        # Grid should still be valid
        self.assertAlmostEqual(t_values[0].item(), 0.0, places=6)
        self.assertAlmostEqual(t_values[-1].item(), 1.0, places=6)

        # The adjusted dt should divide 1 evenly
        num_points = len(t_values)
        if num_points > 1:
            expected_dt = 1.0 / (num_points - 1)
            self.assertAlmostEqual(dt.item(), expected_dt, places=6)

    def test_grid_constructor_integration_with_solver(self):
        """Test that the grid constructor integrates correctly with the solver."""
        mock_model = MockVelocityModel()
        ar_solver = ARSolver(velocity_model=mock_model)

        x_init = torch.zeros(1, 4, 2)
        step_size = 0.1

        # Sample using the solver
        result = ar_solver.sample(
            x_init, step_size=step_size, method="euler", strategy="flow"
        )

        # Verify the grid was used correctly by checking the result is computed
        self.assertEqual(result.shape, x_init.shape)

        # The integration should have advanced from t=0 to t=1
        # With our mock model (velocity = 2*t), the final result should be non-zero
        self.assertFalse(torch.allclose(result, x_init, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
