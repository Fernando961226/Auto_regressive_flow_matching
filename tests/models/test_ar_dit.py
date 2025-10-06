# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import os
import sys
import unittest
from pathlib import Path

import torch

# Add the examples directory to the path so we can import ARDiT
# sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'examples' / 'image' / 'models'))
from examples.image.models.ar_dit import ARDiT


class TestARDiTBasics(unittest.TestCase):
    """Test basic ARDiT functionality."""

    def test_patchify(self):
        """Test the patchify method converts images to patches correctly."""
        # Create a small model for testing
        model = ARDiT(input_size=8, patch_size=2, in_channels=3, hidden_size=64)

        # Test input: batch=2, channels=3, height=8, width=8
        x = torch.randn(2, 3, 8, 8)

        # Apply patchify
        patches = model.patchify(x)

        # Expected output shape: (2, 16, 12) where 16 = (8/2)^2 patches, 12 = 2^2 * 3
        expected_shape = (2, 16, 12)
        self.assertEqual(patches.shape, expected_shape)

    def test_forward_pass(self):
        """Test the complete forward pass of ARDiT."""
        model = ARDiT(
            input_size=8, patch_size=2, in_channels=3, hidden_size=64, depth=2
        )
        x = torch.randn(1, 3, 8, 8)

        # Generate timesteps using batch_training
        x, t, sorted_indices = model.batch_training(x)

        # Forward pass
        output, update_mask = model.forward(
            x, t, sorted_indices=sorted_indices, extra={}
        )

        # Check output shapes
        self.assertEqual(output.shape, x.shape)
        self.assertEqual(update_mask.shape, t.shape)

        # Check that update_mask is boolean
        self.assertEqual(update_mask.dtype, torch.bool)

    def test_shuffle_unshuffle_tokens(self):
        """Test shuffle and unshuffle token operations."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Test Case 1: 2D Tensor (B, T)
        x_2d = (
            torch.tensor([[0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5]])
            .to(device)
            .to(torch.int)
        )
        shuffle_indexes_2d = ARDiT.get_shuffled_indexes(
            x_2d.shape, dim=1, device=device
        )
        x_shuffled_2d = ARDiT.shuffle_tokens(shuffle_indexes_2d, x_2d)
        x_unshuffled_2d = ARDiT.unshuffle_tokens(shuffle_indexes_2d, x_shuffled_2d)

        # Test that x_2d and x_shuffled_2d are not identical
        self.assertFalse(torch.equal(x_2d, x_shuffled_2d))
        torch.testing.assert_close(x_unshuffled_2d, x_2d)

        # Test Case 2: 3D Tensor (B, T, D)
        B, T, D = 1, 10, 12
        x_3d = torch.randint(0, 100, (B, T, D), device=device)
        shuffle_indexes_2d = ARDiT.get_shuffled_indexes((B, T), dim=1, device=device)
        x_shuffled_3d = ARDiT.shuffle_tokens(
            shuffle_indexes_2d.unsqueeze(-1).expand(-1, -1, D), x_3d
        )
        x_unshuffled_3d = ARDiT.unshuffle_tokens(
            shuffle_indexes_2d.unsqueeze(-1).expand(-1, -1, D), x_shuffled_3d
        )

        self.assertFalse(torch.equal(x_3d, x_shuffled_3d))
        torch.testing.assert_close(x_unshuffled_3d, x_3d)


class TestBatchTraining(unittest.TestCase):
    """Test batch training methods."""

    def test_batch_training_basic(self):
        """Test basic functionality of batch_training method."""
        # Create a small model for testing
        model = ARDiT(
            input_size=8,
            patch_size=2,
            in_channels=3,
            hidden_size=64,
            max_un_masked_ratio=0.5,
        )

        # Test input: batch=10, channels=3, height=8, width=8
        x = torch.randn(10, 3, 8, 8)

        # Generate timesteps
        x, t, _ = model.batch_training(x)

        t, _ = t.sort(dim=1, descending=True)
        # Check output shape of t
        expected_shape = (10, 16)  # batch_size=10, num_patches=16
        self.assertEqual(t.shape, expected_shape)

        # Check that all values are in range [0, 1]
        self.assertTrue(torch.all(t >= 0))
        self.assertTrue(torch.all(t <= 1))

        # Check that tokens with same timestep are grouped together
        for i in range(t.shape[0]):
            unique_t, counts = torch.unique(t[i], return_counts=True)
            non_one_timesteps = unique_t[unique_t < 1.0]
            if len(non_one_timesteps) > 0:
                non_one_counts = counts[unique_t < 1.0]
                self.assertTrue(torch.any(non_one_counts > 1))

        # Check that denoised tokens respect max_un_masked_ratio constraint
        denoised_tokens = (t == 1.0).sum(dim=1)
        max_denoised = int(t.shape[1] * model.max_un_masked_ratio)
        self.assertTrue(torch.all(denoised_tokens <= max_denoised))

    def test_batch_training_consistency(self):
        """Test that batch_training produces consistent results across multiple calls."""
        model = ARDiT(
            input_size=8,
            patch_size=2,
            in_channels=3,
            hidden_size=64,
            max_un_masked_ratio=0.3,
        )
        x = torch.randn(1, 3, 8, 8)

        # Generate timesteps multiple times
        _, t1, _ = model.batch_training(x)
        _, t2, _ = model.batch_training(x)

        # Results should be different due to randomness
        self.assertFalse(torch.equal(t1, t2))

        # But shapes should be consistent
        self.assertEqual(t1.shape, t2.shape)

    def test_batch_training_edge_cases(self):
        """Test batch_training with edge cases."""
        # Test with max_un_masked_ratio=0.0 (no tokens should be denoised)
        model = ARDiT(
            input_size=4,
            patch_size=2,
            in_channels=1,
            hidden_size=32,
            max_un_masked_ratio=0.0,
        )
        x = torch.randn(1, 1, 4, 4)  # Very small input: 4 patches total

        _, t, _ = model.batch_training(x)
        denoised_count = (t == 1.0).sum().item()
        self.assertEqual(denoised_count, 0)

        # Test with max_un_masked_ratio=0.5 on small input (ensures at least 2 remaining)
        model.max_un_masked_ratio = 0.5
        _, t, _ = model.batch_training(x)
        denoised_count = (t == 1.0).sum().item()
        # With 4 patches and max_un_masked_ratio=0.5, denoised_count should be 0-2
        self.assertGreaterEqual(denoised_count, 0)
        self.assertLessEqual(denoised_count, 2)
        remaining_count = 4 - denoised_count
        self.assertGreaterEqual(remaining_count, 2)

        # Test that randomness actually produces different results
        denoised_counts = []
        for _ in range(10):
            _, t, _ = model.batch_training(x)
            denoised_counts.append((t == 1.0).sum().item())

        # Should have some variation (not all the same)
        self.assertGreater(len(set(denoised_counts)), 1)

        # Test assertion failure with invalid configuration
        model.max_un_masked_ratio = 0.75
        with self.assertRaises(AssertionError) as context:
            _, t, _ = model.batch_training(x)
        self.assertIn("Configuration error", str(context.exception))

    def test_group_causal_attention(self):
        """Test that batch_training creates proper timestep distribution for group causal attention."""
        # Create model with specific parameters for predictable testing
        model = ARDiT(
            input_size=6,
            patch_size=2,
            in_channels=1,
            hidden_size=32,
            max_un_masked_ratio=0.5,
        )

        # Set seed for reproducible testing
        torch.manual_seed(42)
        x = torch.randn(1, 1, 6, 6)  # 9 patches total

        # Generate timesteps multiple times to check pattern
        for _ in range(5):
            _, t, _ = model.batch_training(x)

            # Check that we have the right number of denoised tokens
            denoised_count = (t[0] == 1.0).sum().item()
            max_denoised = int(t.shape[1] * model.max_un_masked_ratio)
            self.assertLessEqual(denoised_count, max_denoised)

            # Check that denoised count is non-negative
            self.assertGreaterEqual(denoised_count, 0)

            # Check that all timesteps are in valid range [0, 1]
            self.assertTrue(torch.all(t >= 0))
            self.assertTrue(torch.all(t <= 1))

            # Check that we have some variation in timesteps
            unique_t, counts = torch.unique(t[0], return_counts=True)
            self.assertGreater(len(unique_t), 1)

            # Test that sorting works correctly
            t_sorted, _ = torch.sort(t[0], descending=True)
            denoised_count_sorted = (t_sorted == 1.0).sum().item()
            if denoised_count_sorted > 0:
                # All t=1 tokens should be at the beginning after sorting
                self.assertTrue(torch.all(t_sorted[:denoised_count_sorted] == 1.0))
                # Tokens after denoised ones should have t < 1
                if denoised_count_sorted < len(t_sorted):
                    self.assertTrue(torch.all(t_sorted[denoised_count_sorted:] < 1.0))


class TestAttentionMask(unittest.TestCase):
    """Test attention mask creation."""

    def test_attention_mask_creation(self):
        """Test that the attention mask creation logic works correctly."""
        # Create a model to test the method
        model = ARDiT(
            input_size=8, patch_size=2, in_channels=3, hidden_size=64, num_heads=8
        )

        # Test the mask creation logic
        B, T = 2, 8
        H = model.num_heads

        # Create test timesteps with some denoised tokens
        t_sorted = torch.tensor(
            [
                [1.0, 1.0, 0.8, 0.6, 0.4, 0.2, 0.1, 0.0],  # 2 denoised tokens
                [1.0, 1.0, 1.0, 0.7, 0.5, 0.3, 0.1, 0.0],  # 3 denoised tokens
            ]
        )

        # Calculate number of denoised tokens per batch
        num_denoised = (t_sorted == 1).sum(dim=1)
        self.assertTrue(torch.equal(num_denoised, torch.tensor([2, 3])))

        # Create attention mask using the method
        mask = model.create_attention_mask(t_sorted)

        # Check mask properties
        self.assertEqual(mask.shape, (B, H, T, T))
        self.assertTrue(torch.all(mask >= 0))
        self.assertTrue(torch.all(mask <= 1))

        # Check that all heads have the same mask within each batch
        for b in range(B):
            for h in range(1, H):
                self.assertTrue(torch.equal(mask[b, 0], mask[b, h]))

        # Check specific attention patterns (using first head)
        # Token 0 (t=1.0) can only attend to tokens with t >= 1.0
        self.assertEqual(mask[0, 0, 0, 0].item(), 1)
        self.assertEqual(mask[0, 0, 0, 1].item(), 1)
        self.assertEqual(mask[0, 0, 0, 2].item(), 0)
        self.assertEqual(mask[0, 0, 0, 7].item(), 0)

        # Token 2 (t=0.8) can attend to tokens with t >= 0.8
        self.assertEqual(mask[0, 0, 2, 0].item(), 1)
        self.assertEqual(mask[0, 0, 2, 1].item(), 1)
        self.assertEqual(mask[0, 0, 2, 2].item(), 1)
        self.assertEqual(mask[0, 0, 2, 3].item(), 0)


class TestAutoRegressiveTraining(unittest.TestCase):
    """Test auto-regressive training methods."""

    def test_auto_regressive_training_basic(self):
        """Test basic functionality of auto_regressive_training method."""
        # Create a small model for testing
        model = ARDiT(
            input_size=8,
            patch_size=2,
            in_channels=3,
            hidden_size=64,
            max_un_masked_ratio=0.5,
        )

        # Test input: batch=2, channels=3, height=8, width=8
        x = torch.randn(2, 3, 8, 8)

        # Test both modes
        for mode in [0, 1]:
            x_patches, t, _ = model.auto_regressive_training(x, mode=mode)

            # Check output shapes
            expected_patch_shape = (2, 16, 12)  # batch=2, patches=16, patch_dim=12
            self.assertEqual(x_patches.shape, expected_patch_shape)
            expected_t_shape = (2, 16)  # batch=2, patches=16
            self.assertEqual(t.shape, expected_t_shape)

            # Check that all timesteps are in range [0, 1]
            self.assertTrue(torch.all(t >= 0))
            self.assertTrue(torch.all(t <= 1))

            # Check that some tokens have t=1 (denoised tokens)
            denoised_count = (t == 1.0).sum(dim=1)
            self.assertTrue(torch.all(denoised_count >= 0))

            # Check that denoised tokens respect max_un_masked_ratio constraint
            max_denoised = int(t.shape[1] * model.max_un_masked_ratio)
            self.assertTrue(torch.all(denoised_count <= max_denoised))

    def test_auto_regressive_training_mode_0(self):
        """Test auto_regressive_training mode 0 (Time Rand Mode)."""
        model = ARDiT(
            input_size=6,
            patch_size=2,
            in_channels=1,
            hidden_size=32,
            max_un_masked_ratio=0.4,
        )
        x = torch.randn(1, 1, 6, 6)  # 9 patches total

        # Set seed for reproducible testing
        torch.manual_seed(42)

        # Test mode 0 multiple times
        for _ in range(5):
            x_patches, t, _ = model.auto_regressive_training(x, mode=0)

            # Check that we have the right number of denoised tokens
            denoised_count = (t[0] == 1.0).sum().item()
            max_denoised = int(t.shape[1] * model.max_un_masked_ratio)
            self.assertLessEqual(denoised_count, max_denoised)

            # Check that all timesteps are in valid range [0, 1]
            self.assertTrue(torch.all(t >= 0))
            self.assertTrue(torch.all(t <= 1))

            # Check that we have some variation in timesteps
            unique_t, counts = torch.unique(t[0], return_counts=True)
            self.assertGreater(len(unique_t), 1)

            # For mode 0, check that non-denoised tokens have random values
            non_denoised_mask = t[0] < 1.0
            if non_denoised_mask.sum() > 0:
                non_denoised_timesteps = t[0][non_denoised_mask]
                # Should have some variation in non-denoised timesteps
                self.assertGreater(len(torch.unique(non_denoised_timesteps)), 1)

    def test_auto_regressive_training_mode_1(self):
        """Test auto_regressive_training mode 1 (Time Slope Mode)."""
        model = ARDiT(
            input_size=6,
            patch_size=2,
            in_channels=1,
            hidden_size=32,
            max_un_masked_ratio=0.4,
        )
        x = torch.randn(1, 1, 6, 6)  # 9 patches total

        # Set seed for reproducible testing
        torch.manual_seed(42)

        # Test mode 1 multiple times
        for _ in range(5):
            x_patches, t, _ = model.auto_regressive_training(x, mode=1)

            # Check that we have the right number of denoised tokens
            denoised_count = (t[0] == 1.0).sum().item()
            max_denoised = int(t.shape[1] * model.max_un_masked_ratio)
            self.assertLessEqual(denoised_count, max_denoised)

            # Check that all timesteps are in valid range [0, 1]
            self.assertTrue(torch.all(t >= 0))
            self.assertTrue(torch.all(t <= 1))

            # For mode 1, non-denoised tokens should follow a linear slope pattern
            non_denoised_mask = t[0] < 1.0
            if non_denoised_mask.sum() > 1:
                non_denoised_timesteps = t[0][non_denoised_mask]
                sorted_timesteps = torch.sort(non_denoised_timesteps, descending=True)[
                    0
                ]
                # Check that timesteps are generally decreasing
                for i in range(len(sorted_timesteps) - 1):
                    self.assertGreaterEqual(
                        sorted_timesteps[i].item(),
                        sorted_timesteps[i + 1].item() - 1e-6,
                    )

    def test_auto_regressive_training_consistency(self):
        """Test that auto_regressive_training produces consistent results across multiple calls."""
        model = ARDiT(
            input_size=8,
            patch_size=2,
            in_channels=3,
            hidden_size=64,
            max_un_masked_ratio=0.3,
        )
        x = torch.randn(1, 3, 8, 8)

        # Test both modes
        for mode in [0, 1]:
            # Generate timesteps multiple times
            x1, t1, _ = model.auto_regressive_training(x, mode=mode)
            x2, t2, _ = model.auto_regressive_training(x, mode=mode)

            # Results should be different due to randomness
            self.assertFalse(torch.equal(t1, t2))

            # But shapes should be consistent
            self.assertEqual(t1.shape, t2.shape)
            self.assertEqual(x1.shape, x2.shape)

    def test_auto_regressive_training_edge_cases(self):
        """Test auto_regressive_training with edge cases."""
        # Test with max_un_masked_ratio=0.0
        model = ARDiT(
            input_size=4,
            patch_size=2,
            in_channels=1,
            hidden_size=32,
            max_un_masked_ratio=0.0,
        )
        x = torch.randn(1, 1, 4, 4)

        for mode in [0, 1]:
            x_patches, t, _ = model.auto_regressive_training(x, mode=mode)
            denoised_count = (t == 1.0).sum().item()
            self.assertEqual(denoised_count, 0)

        # Test with max_un_masked_ratio=1.0
        model.max_un_masked_ratio = 1.0
        for mode in [0, 1]:
            x_patches, t, _ = model.auto_regressive_training(x, mode=mode)
            denoised_count = (t == 1.0).sum().item()
            self.assertGreaterEqual(denoised_count, 0)
            self.assertLessEqual(denoised_count, 4)

        # Test that randomness produces different results
        for mode in [0, 1]:
            denoised_counts = []
            for _ in range(10):
                x_patches, t, _ = model.auto_regressive_training(x, mode=mode)
                denoised_counts.append((t == 1.0).sum().item())
            self.assertGreater(len(set(denoised_counts)), 1)

        # Test with very small input (1 patch)
        model = ARDiT(
            input_size=2,
            patch_size=2,
            in_channels=1,
            hidden_size=32,
            max_un_masked_ratio=0.5,
        )
        x = torch.randn(1, 1, 2, 2)

        for mode in [0, 1]:
            x_patches, t, _ = model.auto_regressive_training(x, mode=mode)
            self.assertEqual(t.shape, (1, 1))
            self.assertGreaterEqual(t[0, 0].item(), 0)
            self.assertLessEqual(t[0, 0].item(), 1)

    def test_auto_regressive_training_mode_comparison(self):
        """Test that mode 0 and mode 1 produce different patterns."""
        model = ARDiT(
            input_size=8,
            patch_size=2,
            in_channels=1,
            hidden_size=32,
            max_un_masked_ratio=0.4,
        )
        x = torch.randn(1, 1, 8, 8)  # 16 patches total

        # Set seed for reproducible testing
        torch.manual_seed(42)

        # Generate timesteps with both modes
        x_patches_0, t_0, _ = model.auto_regressive_training(x, mode=0)
        x_patches_1, t_1, _ = model.auto_regressive_training(x, mode=1)

        # Both should have same patch shapes
        self.assertEqual(x_patches_0.shape, x_patches_1.shape)
        self.assertEqual(t_0.shape, t_1.shape)

        # Both should have valid timesteps
        self.assertTrue(torch.all(t_0 >= 0) and torch.all(t_0 <= 1))
        self.assertTrue(torch.all(t_1 >= 0) and torch.all(t_1 <= 1))

        # Collect statistics over multiple runs
        mode_1_variations = []
        for _ in range(10):
            x_patches_1, t_1, _ = model.auto_regressive_training(x, mode=1)
            non_denoised_1 = t_1[0][t_1[0] < 1.0]

            if len(non_denoised_1) > 1:
                # Mode 1: linear pattern - check if it's decreasing
                sorted_1 = torch.sort(non_denoised_1, descending=True)[0]
                is_decreasing = torch.all(sorted_1[:-1] >= sorted_1[1:] - 1e-6)
                mode_1_variations.append(is_decreasing.item())

        # Mode 1 should consistently produce decreasing patterns
        if mode_1_variations:
            self.assertGreater(sum(mode_1_variations), len(mode_1_variations) * 0.8)

    def test_auto_regressive_training_batch_processing(self):
        """Test that auto_regressive_training handles multiple batch elements correctly."""
        model = ARDiT(
            input_size=6,
            patch_size=2,
            in_channels=1,
            hidden_size=32,
            max_un_masked_ratio=0.5,
        )
        x = torch.randn(3, 1, 6, 6)  # 3 batch elements, 9 patches each

        for mode in [0, 1]:
            x_patches, t, _ = model.auto_regressive_training(x, mode=mode)

            # Check shapes
            self.assertEqual(x_patches.shape, (3, 9, 4))
            self.assertEqual(t.shape, (3, 9))

            # Check that each batch element is processed independently
            for i in range(3):
                # Each batch element should have valid timesteps
                self.assertTrue(torch.all(t[i] >= 0))
                self.assertTrue(torch.all(t[i] <= 1))

                # Each batch element should respect max_un_masked_ratio
                denoised_count = (t[i] == 1.0).sum().item()
                max_denoised = int(t.shape[1] * model.max_un_masked_ratio)
                self.assertLessEqual(denoised_count, max_denoised)

            # Different batch elements should have different patterns (for random mode)
            if mode == 0:
                unique_patterns = set()
                for i in range(3):
                    pattern = tuple(t[i].tolist())
                    unique_patterns.add(pattern)
                # Should have some variation
                self.assertGreater(len(unique_patterns), 1)


class TestSampleFunction(unittest.TestCase):
    """Test the sample function for generation/inference."""

    def test_sample_basic(self):
        """Test basic functionality of the sample function."""
        model = ARDiT(
            input_size=8, patch_size=2, in_channels=3, hidden_size=64, depth=2
        )
        model.initialize_for_testing()  # Initialize with non-zero weights for testing

        # Create test inputs
        B, T, D = 2, 16, 12  # batch=2, patches=16, patch_dim=12
        x = torch.randn(B, T, D)
        t = torch.rand(B, T) * 1.1  # Random timesteps, some will be larger than 1.0
        t = torch.clamp(t, min=0, max=1.0)  # Make time max has 1.
        sort_indices = torch.arange(T).unsqueeze(0).expand(B, T)  # Identity indices
        un_mask_columns = 8  # Half of the tokens are unmasked

        # Test sample function
        vf = model.sample(x, t, sort_indices, un_mask_columns)

        # Check output shape
        self.assertEqual(vf.shape, (B, T, D))

        # Check that velocity is zero for tokens where t >= 1
        t_mask = t >= 1
        if t_mask.any():
            # All velocities for t = 1 should be zero
            vf_masked = vf[t_mask]
            self.assertTrue(torch.allclose(vf_masked, torch.zeros_like(vf_masked)))

    def test_sample_with_labels(self):
        """Test sample function with class labels."""
        model = ARDiT(
            input_size=8,
            patch_size=2,
            in_channels=3,
            hidden_size=64,
            depth=2,
            num_classes=10,
        )
        model.initialize_for_testing()  # Initialize with non-zero weights for testing

        # Create test inputs
        B, T, D = 2, 16, 12
        x = torch.randn(B, T, D)
        t = torch.rand(B, T) * 1.1  # Random timesteps, some will be larger than 1.0
        t = torch.clamp(t, min=0, max=1.0)  # Make time max has 1.
        sort_indices = torch.arange(T).unsqueeze(0).expand(B, T)
        un_mask_columns = 8
        labels = torch.randint(0, 10, (B,))  # Random class labels

        # Test sample function with labels
        vf = model.sample(x, t, sort_indices, un_mask_columns, label=labels)

        # Check output shape
        self.assertEqual(vf.shape, (B, T, D))

        # Check that velocity is zero for tokens where t >= 1
        t_mask = t >= 1
        if t_mask.any():
            vf_masked = vf[t_mask]
            self.assertTrue(torch.allclose(vf_masked, torch.zeros_like(vf_masked)))

    def test_sample_different_unmask_columns(self):
        """Test sample function with different numbers of unmasked columns."""
        model = ARDiT(
            input_size=8, patch_size=2, in_channels=3, hidden_size=64, depth=2
        )
        model.initialize_for_testing()  # Initialize with non-zero weights for testing

        B, T, D = 1, 16, 12
        x = torch.randn(B, T, D)
        t = torch.rand(B, T) * 1.1  # Random timesteps, some will be larger than 1.0
        t = torch.clamp(t, min=0, max=1.0)  # Make time max has 1.
        sort_indices = torch.arange(T).unsqueeze(0).expand(B, T)

        # Test with different numbers of unmasked columns
        for un_mask_columns in [1, 4, 8, 12, 16]:
            vf = model.sample(x, t, sort_indices, un_mask_columns)

            # Check output shape
            self.assertEqual(vf.shape, (B, T, D))

            # Check that only the specified columns have non-zero velocity
            # (except for t >= 1 tokens which should always be zero)
            t_mask = t >= 1
            if not t_mask.all():  # If there are some t < 1 tokens
                # Check that velocities are zero for t >= 1
                vf_masked = vf[t_mask]
                self.assertTrue(torch.allclose(vf_masked, torch.zeros_like(vf_masked)))

    def test_sample_consistency(self):
        """Test that sample function produces consistent results for the same inputs."""
        model = ARDiT(
            input_size=8, patch_size=2, in_channels=3, hidden_size=64, depth=2
        )
        model.initialize_for_testing()  # Initialize with non-zero weights for testing

        B, T, D = 1, 16, 12
        x = torch.randn(B, T, D)
        t = torch.rand(B, T) * 1.1  # Random timesteps, some will be larger than 1.0
        t = torch.clamp(t, min=0, max=1.0)  # Make time max has 1.

        sort_indices = torch.arange(T).unsqueeze(0).expand(B, T)
        un_mask_columns = 8

        # Set model to eval mode for deterministic behavior
        model.eval()

        # Run sample function multiple times
        vf1 = model.sample(x, t, sort_indices, un_mask_columns)
        vf2 = model.sample(x, t, sort_indices, un_mask_columns)

        # Results should be identical (in eval mode)
        self.assertTrue(torch.allclose(vf1, vf2))

    def test_sample_different_batch_sizes(self):
        """Test sample function with different batch sizes."""
        model = ARDiT(
            input_size=8, patch_size=2, in_channels=3, hidden_size=64, depth=2
        )
        model.initialize_for_testing()  # Initialize with non-zero weights for testing

        T, D = 16, 12

        # Test different batch sizes
        for B in [1, 2, 4]:
            x = torch.randn(B, T, D)
            t = torch.rand(B, T) * 1.1  # Random timesteps, some will be larger than 1.0
            t = torch.clamp(t, min=0, max=1.0)  # Make time max has 1.
            sort_indices = torch.arange(T).unsqueeze(0).expand(B, T)
            un_mask_columns = 8

            vf = model.sample(x, t, sort_indices, un_mask_columns)

            # Check output shape
            self.assertEqual(vf.shape, (B, T, D))

    def test_sample_edge_cases(self):
        """Test sample function with edge cases."""
        model = ARDiT(
            input_size=8, patch_size=2, in_channels=3, hidden_size=64, depth=2
        )
        model.initialize_for_testing()  # Initialize with non-zero weights for testing

        B, T, D = 1, 16, 12
        x = torch.randn(B, T, D)
        sort_indices = torch.arange(T).unsqueeze(0).expand(B, T)

        # Test with all tokens having t = 1 (should all be zero)
        t_all_ge_1 = torch.ones(B, T)
        vf = model.sample(x, t_all_ge_1, sort_indices, T)  # All tokens unmasked
        self.assertTrue(torch.allclose(vf, torch.zeros_like(vf)))

        # Test with all tokens having t < 1 (should have non-zero velocities)
        t_all_lt_1 = torch.rand(B, T) * 0.9  # All < 1
        vf = model.sample(x, t_all_lt_1, sort_indices, T)
        self.assertFalse(torch.allclose(vf, torch.zeros_like(vf)))

    def test_sample_with_shuffled_indices(self):
        """Test sample function with shuffled sort indices."""
        model = ARDiT(
            input_size=8, patch_size=2, in_channels=3, hidden_size=64, depth=2
        )
        model.initialize_for_testing()  # Initialize with non-zero weights for testing

        B, T, D = 2, 16, 12
        x = torch.randn(B, T, D)
        t = torch.rand(B, T)

        # Create shuffled indices
        sort_indices = torch.stack([torch.randperm(T) for _ in range(B)])

        un_mask_columns = 8

        vf = model.sample(x, t, sort_indices, un_mask_columns)

        # Check output shape
        self.assertEqual(vf.shape, (B, T, D))

        # Check that velocity is zero for t >= 1 tokens
        t_mask = t >= 1
        if t_mask.any():
            vf_masked = vf[t_mask]
            self.assertTrue(torch.allclose(vf_masked, torch.zeros_like(vf_masked)))

    def test_sample_unmask_columns_control(self):
        """Test that un_mask_columns correctly controls which tokens get non-zero velocity."""
        model = ARDiT(
            input_size=8, patch_size=2, in_channels=3, hidden_size=64, depth=2
        )
        model.initialize_for_testing()  # Initialize with non-zero weights for testing

        B, T, D = 2, 16, 12
        x = torch.randn(B, T, D)
        t = (
            torch.rand(B, T) * 0.9
        )  # All tokens have t < 1 to avoid zero velocity from t >= 1
        sort_indices = (
            torch.arange(T).unsqueeze(0).expand(B, T)
        )  # Identity indices for easier testing

        # Test with different un_mask_columns values
        for un_mask_columns in [1, 4, 8, 12]:
            vf = model.sample(x, t, sort_indices, un_mask_columns)

            # Check output shape
            self.assertEqual(vf.shape, (B, T, D))

            # Count non-zero tokens per batch
            for b in range(B):
                # Calculate which tokens should have non-zero velocity
                # After sorting by sort_indices, the first un_mask_columns tokens should be processed
                # Since sort_indices is identity, tokens 0 to un_mask_columns-1 should have non-zero velocity
                expected_nonzero_mask = torch.zeros(T, dtype=torch.bool)
                expected_nonzero_mask[:un_mask_columns] = True

                # Get actual non-zero mask (any dimension with non-zero values)
                actual_nonzero_mask = torch.any(vf[b] != 0, dim=-1)

                # Check that exactly the expected tokens have non-zero velocity
                self.assertTrue(
                    torch.equal(actual_nonzero_mask, expected_nonzero_mask),
                    f"Batch {b}: Expected non-zero tokens {expected_nonzero_mask.nonzero().flatten().tolist()}, "
                    f"but got {actual_nonzero_mask.nonzero().flatten().tolist()}",
                )

                # Check that we have exactly un_mask_columns non-zero tokens
                num_nonzero = actual_nonzero_mask.sum().item()
                self.assertEqual(
                    num_nonzero,
                    un_mask_columns,
                    f"Expected {un_mask_columns} non-zero tokens, but got {num_nonzero}",
                )

    def test_sample_unmask_columns_with_shuffled_indices(self):
        """Test un_mask_columns with shuffled sort indices to ensure correct token selection."""
        model = ARDiT(
            input_size=8, patch_size=2, in_channels=3, hidden_size=64, depth=2
        )
        model.initialize_for_testing()  # Initialize with non-zero weights for testing

        B, T, D = 2, 16, 12
        x = torch.randn(B, T, D)
        t = torch.rand(B, T) * 0.9  # All tokens have t < 1

        # Create specific shuffle indices for predictable testing
        sort_indices = torch.tensor(
            [
                [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],  # Identity
                [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0],  # Reversed
            ]
        )

        un_mask_columns_list = [0, 1, 2, 3, 4]
        for un_mask_columns in un_mask_columns_list:
            vf = model.sample(x, t, sort_indices, un_mask_columns)

            # Check output shape
            self.assertEqual(vf.shape, (B, T, D))

            for b in range(B):
                # Get the first un_mask_columns indices from sort_indices
                # These are the tokens that should be processed (have non-zero velocity)
                expected_processed_indices = sort_indices[b, :un_mask_columns]
                expected_processed_indices, _ = torch.sort(expected_processed_indices)

                # Check which tokens actually have non-zero velocity
                actual_nonzero_mask = torch.any(vf[b] != 0, dim=-1)
                actual_processed_indices = torch.where(actual_nonzero_mask)[0]
                actual_processed_indices, _ = torch.sort(actual_processed_indices)

                # The processed indices should match the first un_mask_columns from sort_indices
                self.assertTrue(
                    torch.equal(actual_processed_indices, expected_processed_indices),
                    f"Batch {b}: Expected processed indices {expected_processed_indices.tolist()}, "
                    f"but got {actual_processed_indices.tolist()}",
                )

                # Verify we have exactly un_mask_columns non-zero tokens
                num_nonzero = actual_nonzero_mask.sum().item()
                self.assertEqual(num_nonzero, un_mask_columns)


if __name__ == "__main__":
    print(os.getcwd())
    unittest.main()
