import torch
import torch.nn as nn


class GenericEmbeddings(nn.Module):
    """
    Learnable grid embeddings for a 1D continuous value with flexible interpolation.

    Args:
        num_embeddings (int): The total number of learnable embedding points.
        embedding_dim (int): The dimensionality of the embedding vectors.
        min_val (float): The minimum value of the input range.
        max_val (float): The maximum value of the input range.
        interpolation_mode (str, optional): The interpolation method.
                                            Supports 'linear', 'nearest', 'cubic'.
                                            Defaults to 'linear'.

    Raises:
        ValueError: If min_val is not less than max_val, num_embeddings is less than 2,
                   interpolation_mode is not 'linear', 'nearest', or 'cubic', or
                   interpolation_mode is 'cubic' and num_embeddings is less than 4.
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        min_val: float,
        max_val: float,
        interpolation_mode: str = "linear",
    ):
        super().__init__()

        if not min_val < max_val:
            raise ValueError("min_val must be less than max_val.")
        if num_embeddings < 2:
            raise ValueError("num_embeddings must be at least 2.")
        if interpolation_mode not in ["linear", "nearest", "cubic"]:
            raise ValueError(
                "interpolation_mode must be 'linear', 'nearest', or 'cubic'."
            )
        if interpolation_mode == "cubic" and num_embeddings < 4:
            raise ValueError(
                "Cubic interpolation requires at least 4 embedding points."
            )

        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.min_val = min_val
        self.max_val = max_val
        self.interpolation_mode = interpolation_mode

        # The distance between each grid point
        self.spacing = (max_val - min_val) / (num_embeddings - 1)

        # Create the learnable embedding lookup table
        self.embeddings = nn.Embedding(self.num_embeddings, self.embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Projects a tensor of continuous values to their embedding representation.

        Args:
            x (torch.Tensor): A tensor of any shape containing values in the range [min_val, max_val].

        Returns:
            torch.Tensor: The corresponding embeddings, with shape (*x.shape, embedding_dim).
        """
        # 1. Clamp input values and map them to the grid's scale
        x_clamped = torch.clamp(x, self.min_val, self.max_val)
        x_scaled = (x_clamped - self.min_val) / self.spacing

        # --- Nearest Neighbor Interpolation ---
        if self.interpolation_mode == "nearest":
            idx = x_scaled.round().long()
            # Clamp indices to be safe
            idx = torch.clamp(idx, 0, self.num_embeddings - 1)
            return self.embeddings(idx)

        # --- Linear & Cubic Interpolation ---
        # Get the index of the grid point to the left of the input
        idx_floor = x_scaled.floor().long()

        # Get the fractional part for interpolation
        alpha = (x_scaled - idx_floor.float()).unsqueeze(-1)

        # --- Linear Interpolation ---
        if self.interpolation_mode == "linear":
            idx_ceil = torch.clamp(idx_floor + 1, 0, self.num_embeddings - 1)
            idx_floor = torch.clamp(idx_floor, 0, self.num_embeddings - 1)

            emb_floor = self.embeddings(idx_floor)
            emb_ceil = self.embeddings(idx_ceil)
            return torch.lerp(emb_floor, emb_ceil, alpha)

        # --- Cubic (Catmull-Rom) Interpolation ---
        if self.interpolation_mode == "cubic":
            # We need 4 points: p0, p1, p2, p3
            idx1 = torch.clamp(idx_floor, 0, self.num_embeddings - 1)
            idx0 = torch.clamp(idx_floor - 1, 0, self.num_embeddings - 1)
            idx2 = torch.clamp(idx_floor + 1, 0, self.num_embeddings - 1)
            idx3 = torch.clamp(idx_floor + 2, 0, self.num_embeddings - 1)

            p0 = self.embeddings(idx0)
            p1 = self.embeddings(idx1)
            p2 = self.embeddings(idx2)
            p3 = self.embeddings(idx3)

            # Catmull-Rom spline formula
            alpha2 = alpha * alpha
            alpha3 = alpha2 * alpha

            c0 = p1
            c1 = -0.5 * p0 + 0.5 * p2
            c2 = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3
            c3 = -0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3

            return c0 + c1 * alpha + c2 * alpha2 + c3 * alpha3


class SpatialEmbeddings(GenericEmbeddings):
    """A wrapper for spatial coordinates, typically in [-6, 6]."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        interpolation_mode: str = "linear",
    ):
        super().__init__(
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            min_val=-6.0,
            max_val=6.0,
            interpolation_mode=interpolation_mode,
        )


class TemporalEmbeddings(GenericEmbeddings):
    """A wrapper for temporal values, typically in [0, 1]."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        interpolation_mode: str = "linear",
    ):
        super().__init__(
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            min_val=0.0,
            max_val=1.0,
            interpolation_mode=interpolation_mode,
        )


# --- Example Usage ---
if __name__ == "__main__":
    # --- Spatial Embedding Example ---
    print("--- Spatial Embeddings (Range: -6 to 6) ---")

    # Initialize with 13 points to have embeddings at each integer from -6 to 6
    spatial_emb_linear = SpatialEmbeddings(
        num_embeddings=13, embedding_dim=8, interpolation_mode="linear"
    )
    spatial_emb_cubic = SpatialEmbeddings(
        num_embeddings=13, embedding_dim=8, interpolation_mode="cubic"
    )

    x_input = torch.tensor([-5.5, -5.25, 0.0, 2.5, 2.75])

    output_linear = spatial_emb_linear(x_input)
    output_cubic = spatial_emb_cubic(x_input)

    print(f"Input shape: {x_input.shape}")
    print(f"Output shape (Linear): {output_linear.shape}")
    print(f"Output shape (Cubic):  {output_cubic.shape}\n")
    print("Output for x=-5.25 (Linear):\n", output_linear[1])
    print("Output for x=-5.25 (Cubic):\n", output_cubic[1])

    # --- Temporal Embedding Example ---
    print("\n--- Temporal Embeddings (Range: 0 to 1) ---")

    # Use 11 points for embeddings at 0.0, 0.1, 0.2, ..., 1.0
    temporal_emb = TemporalEmbeddings(
        num_embeddings=11, embedding_dim=32, interpolation_mode="cubic"
    )

    t_input = torch.rand(4, 5)  # Example 2D tensor of time values

    temporal_output = temporal_emb(t_input)
    print(f"Input shape: {t_input.shape}")
    print(f"Output shape: {temporal_output.shape}")
