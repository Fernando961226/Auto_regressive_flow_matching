# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
import math
import warnings
from re import X
from typing import Callable, Optional, Union

import torch
import tqdm
from torch import Tensor

from flow_matching.solver.solver import Solver
from flow_matching.utils import ModelWrapper


class ARSolver(Solver):
    """
    A custom ODE solver for autoregressive models where each token can have an individual time `t`.

    This solver does not use `torchdiffeq` and instead implements numerical methods to handle
    per-token time tensors. It supports various sampling strategies for generation.
    """

    def __init__(self, velocity_model: Union[ModelWrapper, Callable]):
        super().__init__()
        self.velocity_model = velocity_model

    def _euler_step(
        self, x: Tensor, t: Tensor, dt: float, **model_extras
    ) -> tuple[Tensor]:
        """Performs a single Euler integration step."""
        v_t = self.velocity_model(x, t, **model_extras)
        x_next = x + v_t * dt
        return x_next

    def _midpoint_step(
        self, x: Tensor, t: Tensor, dt: float, **model_extras
    ) -> tuple[Tensor]:
        """Performs a single Midpoint integration step."""
        v1 = self.velocity_model(x, t, **model_extras)
        x_mid = x + v1 * (dt / 2)
        t_mid = t + (dt / 2)

        v2 = self.velocity_model(x_mid, t_mid, **model_extras)
        x_next = x + v2 * dt
        return x_next

    @torch.no_grad()
    def sample(
        self,
        x_init: Tensor,
        step_size: float = 0.1,
        method: str = "euler",
        strategy: str = "flow",
        return_intermediates: bool = False,
        **model_extras,
    ) -> Tensor:
        """
        Samples from the model using a specified numerical integration method and generation strategy.

        Args:
            x_init (Tensor): Initial noise tensor of shape (B, T, D).
            step_size (float): Step size for integration.
            method (str): Integration method, either 'euler' or 'midpoint'.
            strategy (str): Generation strategy, one of 'flow', 'autoregressive', 'batched', 'ladder'.
            **model_extras (dict): Additional arguments for the model, such as 'label' or cfg_scale.

        """
        # check which solver method to use
        if method == "euler":
            step_fn = self._euler_step
        elif method == "midpoint":
            step_fn = self._midpoint_step
        else:
            raise ValueError(f"Unknown integration method: {method}")

        device = x_init.device
        # change the shape of the image to B,T,D
        x_t = self.velocity_model.patchify(x_init)
        B, T, D = x_t.shape

        # Create predefined time grid which starts at 0.0 and ends at 1.0
        assert step_size > 0, "Step size must be positive"
        assert step_size <= 1, "Step size must be less than or equal to 1"

        t_values, dt = ARSolver._grid_constructor(step_size, device)
        t_index = torch.zeros(B, T, device=device).to(torch.long)
        num_steps = t_values.shape[0] - 1

        if strategy == "flow":
            if return_intermediates:
                sol = torch.empty((num_steps + 1, B, T), device=device)
                sol[0, ...] = x_t

            # indices that do nothing, and all tokens are unmasked
            indices = torch.arange(T, device=device).expand(B, T)
            model_extras["sort_indices"] = indices
            model_extras["un_mask_columns"] = T

            for i in tqdm.tqdm(range(num_steps), desc="Flow Sampling"):
                t = t_values[t_index]
                x_t = step_fn(x_t, t, dt, **model_extras)
                t_index += 1
                if return_intermediates:
                    sol[i + 1, ...] = x_t
            if return_intermediates:
                return self.velocity_model.unpatchify(sol)
            else:
                return self.velocity_model.unpatchify(x_t)

        elif strategy == "autoregressive":

            if return_intermediates:
                sol = torch.empty(((num_steps) * T + 1, B, T), device=device)
                sol[0, ...] = x_t
            # Get shuffled indexes
            indices = self.velocity_model.get_shuffled_indexes(
                (B, T), dim=1, device=device
            )
            model_extras["sort_indices"] = indices

            for i in tqdm.tqdm(range(T), desc="Auto-regressive"):
                model_extras["un_mask_columns"] = i + 1

                for j in tqdm.tqdm(range(num_steps)):
                    t = t_values[t_index]
                    x_t = step_fn(x_t, t, dt, **model_extras)
                    t_index[:, i + 1 :] += 1

                    if return_intermediates:
                        sol[i + j + 1, ...] = x_t

            if return_intermediates:
                return self.velocity_model.unpatchify(sol)
            else:
                return self.velocity_model.unpatchify(x_t)

    @staticmethod
    def _grid_constructor(step_size, device):
        num_steps = 1 / step_size

        if num_steps.is_integer():
            t = torch.linspace(0, 1, int(num_steps), device=device)
        else:
            warnings.warn(f"step size {step_size} does not fit neatly")
            num_steps = math.ceil(num_steps)
            warnings.warn(f"Step sized changed from {step_size} to {1/num_steps}")
            step_size = 1 / num_steps
            t = torch.linspace(0, 1, num_steps, device=device)

        return t, torch.tensor(step_size, device=device)
