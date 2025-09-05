# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

from typing import Callable, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor
from torchdiffeq import odeint

from flow_matching.solver.solver import Solver
from flow_matching.utils import gradient, ModelWrapper


class ODESolver(Solver):
    """A class to solve ordinary differential equations (ODEs) using a specified velocity model.

    This class utilizes a velocity field model to solve ODEs over a given time grid using numerical ode solvers.

    Args:
        velocity_model (Union[ModelWrapper, Callable]): a velocity field model receiving :math:`(x,t)` and returning :math:`u_t(x)`
    """

    def __init__(self, velocity_model: Union[ModelWrapper, Callable]):
        super().__init__()
        self.velocity_model = velocity_model

    def sample(
        self,
        x_init: Tensor,
        step_size: Optional[float],
        method: str = "euler",
        atol: float = 1e-5,
        rtol: float = 1e-5,
        time_grid: Tensor = torch.tensor([0.0, 1.0]),
        return_intermediates: bool = False,
        enable_grad: bool = False,
        **model_extras,
    ) -> Union[Tensor, Sequence[Tensor]]:
        r"""Solve the ODE with the velocity field.

        Example:

        .. code-block:: python

            import torch
            from flow_matching.utils import ModelWrapper
            from flow_matching.solver import ODESolver

            class DummyModel(ModelWrapper):
                def __init__(self):
                    super().__init__(None)

                def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
                    return torch.ones_like(x) * 3.0 * t**2

            velocity_model = DummyModel()
            solver = ODESolver(velocity_model=velocity_model)
            x_init = torch.tensor([0.0, 0.0])
            step_size = 0.001
            time_grid = torch.tensor([0.0, 1.0])

            result = solver.sample(x_init=x_init, step_size=step_size, time_grid=time_grid)

        Args:
            x_init (Tensor): initial conditions (e.g., source samples :math:`X_0 \sim p`). Shape: [batch_size, ...].
            step_size (Optional[float]): The step size. Must be None for adaptive step solvers.
            method (str): A method supported by torchdiffeq. Defaults to "euler". Other commonly used solvers are "dopri5", "midpoint" and "heun3". For a complete list, see torchdiffeq.
            atol (float): Absolute tolerance, used for adaptive step solvers.
            rtol (float): Relative tolerance, used for adaptive step solvers.
            time_grid (Tensor): The process is solved in the interval [min(time_grid, max(time_grid)] and if step_size is None then time discretization is set by the time grid. May specify a descending time_grid to solve in the reverse direction. Defaults to torch.tensor([0.0, 1.0]).
            return_intermediates (bool, optional): If True then return intermediate time steps according to time_grid. Defaults to False.
            enable_grad (bool, optional): Whether to compute gradients during sampling. Defaults to False.
            **model_extras: Additional input for the model.

        Returns:
            Union[Tensor, Sequence[Tensor]]: The last timestep when return_intermediates=False, otherwise all values specified in time_grid.
        """

        time_grid = time_grid.to(x_init.device)

        def ode_func(t, x):
            return self.velocity_model(x=x, t=t, **model_extras)

        ode_opts = {"step_size": step_size} if step_size is not None else {}

        with torch.set_grad_enabled(enable_grad):
            # Approximate ODE solution with numerical ODE solver
            sol = odeint(
                ode_func,
                x_init,
                time_grid,
                method=method,
                options=ode_opts,
                atol=atol,
                rtol=rtol,
            )

        if return_intermediates:
            return sol
        else:
            return sol[-1]

    def compute_likelihood(
        self,
        x_1: Tensor,
        log_p0: Callable[[Tensor], Tensor],
        step_size: Optional[float],
        method: str = "euler",
        atol: float = 1e-5,
        rtol: float = 1e-5,
        time_grid: Tensor = torch.tensor([1.0, 0.0]),
        return_intermediates: bool = False,
        exact_divergence: bool = False,
        enable_grad: bool = False,
        **model_extras,
    ) -> Union[Tuple[Tensor, Tensor], Tuple[Sequence[Tensor], Tensor]]:
        r"""Solve for log likelihood given a target sample at :math:`t=0`.

        Works similarly to sample, but solves the ODE in reverse to compute the log-likelihood. The velocity model must be differentiable with respect to x.
        The function assumes log_p0 is the log probability of the source distribution at :math:`t=0`.

        Args:
            x_1 (Tensor): target sample (e.g., samples :math:`X_1 \sim p_1`).
            log_p0 (Callable[[Tensor], Tensor]): Log probability function of the source distribution.
            step_size (Optional[float]): The step size. Must be None for adaptive step solvers.
            method (str): A method supported by torchdiffeq. Defaults to "euler". Other commonly used solvers are "dopri5", "midpoint" and "heun3". For a complete list, see torchdiffeq.
            atol (float): Absolute tolerance, used for adaptive step solvers.
            rtol (float): Relative tolerance, used for adaptive step solvers.
            time_grid (Tensor): If step_size is None then time discretization is set by the time grid. Must start at 1.0 and end at 0.0, otherwise the likelihood computation is not valid. Defaults to torch.tensor([1.0, 0.0]).
            return_intermediates (bool, optional): If True then return intermediate time steps according to time_grid. Otherwise only return the final sample. Defaults to False.
            exact_divergence (bool): Whether to compute the exact divergence or use the Hutchinson estimator.
            enable_grad (bool, optional): Whether to compute gradients during sampling. Defaults to False.
            **model_extras: Additional input for the model.

        Returns:
            Union[Tuple[Tensor, Tensor], Tuple[Sequence[Tensor], Tensor]]: Samples at time_grid and log likelihood values of given x_1.
        """
        assert (
            time_grid[0] == 1.0 and time_grid[-1] == 0.0
        ), f"Time grid must start at 1.0 and end at 0.0. Got {time_grid}"

        # Fix the random projection for the Hutchinson divergence estimator
        if not exact_divergence:
            z = (torch.randn_like(x_1).to(x_1.device) < 0) * 2.0 - 1.0

        def ode_func(x, t):
            return self.velocity_model(x=x, t=t, **model_extras)

        def dynamics_func(t, states):
            xt = states[0]
            with torch.set_grad_enabled(True):
                xt.requires_grad_()
                ut = ode_func(xt, t)

                if exact_divergence:
                    # Compute exact divergence
                    div = 0
                    for i in range(ut.flatten(1).shape[1]):
                        div += gradient(ut[:, i], xt, create_graph=True)[:, i]
                else:
                    # Compute Hutchinson divergence estimator E[z^T D_x(ut) z]
                    ut_dot_z = torch.einsum(
                        "ij,ij->i", ut.flatten(start_dim=1), z.flatten(start_dim=1)
                    )
                    grad_ut_dot_z = gradient(ut_dot_z, xt)
                    div = torch.einsum(
                        "ij,ij->i",
                        grad_ut_dot_z.flatten(start_dim=1),
                        z.flatten(start_dim=1),
                    )

            return ut.detach(), div.detach()

        y_init = (x_1, torch.zeros(x_1.shape[0], device=x_1.device))
        ode_opts = {"step_size": step_size} if step_size is not None else {}

        with torch.set_grad_enabled(enable_grad):
            sol, log_det = odeint(
                dynamics_func,
                y_init,
                time_grid,
                method=method,
                options=ode_opts,
                atol=atol,
                rtol=rtol,
            )

        x_source = sol[-1]
        source_log_p = log_p0(x_source)

        if return_intermediates:
            return sol, source_log_p + log_det[-1]
        else:
            return sol[-1], source_log_p + log_det[-1]

    def velocity_field_grid(
        self,
        time_steps: Union[Sequence[float], Tensor],
        x_range: Tuple[float, float] = (-3.0, 3.0),
        y_range: Tuple[float, float] = (-3.0, 3.0),
        num_points: int = 25,
        batch_size: Optional[int] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        normalize: bool = False,
        enable_grad: bool = False,
        **model_extras,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Evaluate the velocity field on a 2D grid for given time steps.

        Intended for visualization (e.g., matplotlib quiver). Returns grid coordinates and
        stacked velocity components for each time step.

        Args:
            time_steps (Union[Sequence[float], Tensor]): Sequence of time values to evaluate at. Can be list/tuple or a tensor.
            x_range (Tuple[float, float]): Range for x-axis (min, max). Defaults to (-3, 3).
            y_range (Tuple[float, float]): Range for y-axis (min, max). Defaults to (-3, 3).
            num_points (int): Number of grid points per axis. Defaults to 25.
            batch_size (Optional[int]): Optional batch size for evaluating the model in chunks to reduce memory.
            device (Optional[torch.device]): Torch device for computation. Defaults to CPU if not provided.
            dtype (Optional[torch.dtype]): Torch dtype for the grid tensors. Defaults to float32 if not provided.
            normalize (bool): If True, return unit vectors for (U, V) per grid point.
            enable_grad (bool): Whether to enable gradients during evaluation. Defaults to False.
            **model_extras: Extra inputs forwarded to the velocity model.

        Returns:
            Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]: A tuple containing:
                - times: Tensor [T] with time values
                - X: Meshgrid tensor of shape [H, W] with x-coordinates
                - Y: Meshgrid tensor of shape [H, W] with y-coordinates
                - U: Tensor of shape [T, H, W] with x-velocity components
                - V: Tensor of shape [T, H, W] with y-velocity components

        Notes:
            - If the underlying model returns dimensionality != 2, U and V will take the first two components.
            - Use matplotlib.pyplot.quiver(X.cpu(), Y.cpu(), U[t].cpu(), V[t].cpu()) to plot for a given t-index.
        """
        # Prepare time tensor
        if isinstance(time_steps, torch.Tensor):
            times = time_steps.detach().clone()
        else:
            times = torch.tensor(list(time_steps), dtype=torch.float32)

        # Device / dtype defaults
        if device is None:
            device = times.device if times.is_cuda else torch.device("cpu")
        if dtype is None:
            dtype = torch.float32

        times = times.to(device=device, dtype=dtype)

        # Build grid
        xs = torch.linspace(
            x_range[0], x_range[1], num_points, device=device, dtype=dtype
        )
        ys = torch.linspace(
            y_range[0], y_range[1], num_points, device=device, dtype=dtype
        )
        Y, X = torch.meshgrid(ys, xs, indexing="ij")  # shapes [H, W]
        H, W = Y.shape
        grid_points = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1)  # [H*W, 2]

        # Containers for velocities per time
        U_list: list[Tensor] = []
        V_list: list[Tensor] = []

        def eval_in_batches(points: Tensor, t_value: float) -> Tensor:
            # Evaluate velocity_model at all grid points for a fixed time
            total = points.shape[0]
            if batch_size is None or batch_size >= total:
                t_vec = torch.full((total,), float(t_value), device=device, dtype=dtype)
                with torch.set_grad_enabled(enable_grad):
                    vel = self.velocity_model(x=points, t=t_vec, **model_extras)
                return vel
            else:
                chunks: list[Tensor] = []
                for start in range(0, total, batch_size):
                    end = min(start + batch_size, total)
                    pts = points[start:end]
                    t_vec = torch.full(
                        (pts.shape[0],), float(t_value), device=device, dtype=dtype
                    )
                    with torch.set_grad_enabled(enable_grad):
                        v = self.velocity_model(x=pts, t=t_vec, **model_extras)
                    chunks.append(v)
                return torch.cat(chunks, dim=0)

        # Loop over time steps
        for t in times:
            vel = eval_in_batches(grid_points, float(t.item()))  # [H*W, D]
            # Ensure at least two components
            if vel.dim() == 1:
                vel = vel.unsqueeze(-1)
            if vel.size(-1) < 2:
                # Pad with zeros to have 2 components for quiver plots
                pad = 2 - vel.size(-1)
                vel = torch.nn.functional.pad(vel, (0, pad))

            vel_xy = vel[:, :2].reshape(H, W, 2)
            U = vel_xy[..., 0]
            V = vel_xy[..., 1]

            if normalize:
                mag = torch.clamp(torch.sqrt(U**2 + V**2), min=1e-8)
                U = U / mag
                V = V / mag

            U_list.append(U)
            V_list.append(V)

        U_stack = torch.stack(U_list, dim=0)  # [T, H, W]
        V_stack = torch.stack(V_list, dim=0)  # [T, H, W]

        return times, X, Y, U_stack, V_stack
