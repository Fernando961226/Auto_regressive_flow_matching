# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# GLIDE: https://github.com/openai/glide-text2im
# MAE: https://github.com/facebookresearch/mae/blob/main/models_mae.py
# --------------------------------------------------------


import torch
import torch.nn as nn
from einops import rearrange
from timm.models.vision_transformer import Mlp

from .dit import get_2d_sincos_pos_embed, LabelEmbedder, TimestepEmbedder


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        assert dim % num_heads == 0, "dim should be divisible by num_heads"
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, mask=None):
        B, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale

        if mask is not None:
            attn = attn.masked_fill(mask == 0, float("-inf"))

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class ARDiTBlock(nn.Module):
    """
    An AR-DiT block with adaptive layer norm zero (adaLN-Zero) conditioning.
    """

    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, **block_kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(
            hidden_size, num_heads=num_heads, qkv_bias=True, **block_kwargs
        )
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(
            in_features=hidden_size,
            hidden_features=mlp_hidden_dim,
            act_layer=approx_gelu,
            drop=0,
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c, mask=None):
        (
            shift_msa,
            scale_msa,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ) = self.adaLN_modulation(c).chunk(6, dim=-1)
        x = x + gate_msa * self.attn(
            modulate(self.norm1(x), shift_msa, scale_msa), mask=mask
        )
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class FinalLayer(nn.Module):
    """
    The final layer of AR-DiT.
    """

    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(
            hidden_size, patch_size * patch_size * out_channels, bias=True
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class ARDiT(nn.Module):
    """
    Autoregressive Diffusion model with a Transformer backbone.
    """

    def __init__(
        self,
        input_size=32,
        patch_size=4,
        in_channels=4,
        hidden_size=1152,
        depth=28,
        num_heads=16,
        mlp_ratio=4.0,
        class_dropout_prob=0.1,
        num_classes=1000,
        max_un_masked_ratio=0.3,
        training_method_prob=0.5,  # Porbability of doing auto_regressive instead of batch method.
        training_auto_regressive_mode_prob=0.7,  # Probability of training using mode 0 vs mode 1 in autoregressive
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.num_classes = num_classes
        self.max_un_masked_ratio = max_un_masked_ratio  # When training the maximun number of tokens that are allowed to have t=1
        self.training_method_prob = training_method_prob
        self.training_auto_regressive_mode_prob = training_auto_regressive_mode_prob

        # self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)
        self.x_embedder = nn.Linear(
            self.patch_size**2 * self.in_channels, hidden_size, bias=True
        )
        self.t_embedder = TimestepEmbedder(hidden_size)

        if self.num_classes is not None:
            self.y_embedder = LabelEmbedder(
                self.num_classes, hidden_size, class_dropout_prob
            )
        else:
            self.y_embedder = None

        self.num_patches = self.get_patch_num(input_size, patch_size)
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.num_patches, hidden_size), requires_grad=False
        )

        self.blocks = nn.ModuleList(
            [
                ARDiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio)
                for _ in range(depth)
            ]
        )
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)
        self.initialize_weights()

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        # Initialize (and freeze) pos_embed by sin-cos embedding:
        pos_embed = get_2d_sincos_pos_embed(
            self.pos_embed.shape[-1], int(self.num_patches**0.5)
        )
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        w = self.x_embedder.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.bias, 0)

        # Initialize label embedding table:
        if self.y_embedder is not None:
            nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers in DiT blocks:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def initialize_for_testing(self):
        """
        Re-initialize output layers with small random weights for testing purposes.
        This allows tests to verify model behavior with non-zero outputs.
        Note: This should NOT be used for training - use initialize_weights() instead.
        """
        # Re-initialize output layers with small random weights
        nn.init.normal_(self.final_layer.adaLN_modulation[-1].weight, std=0.02)
        nn.init.normal_(self.final_layer.linear.weight, std=0.02)

    def patchify(self, x):
        """
        Input x: (..., C, H, W)
        ouput x: (..., T, D)
        """
        c = self.out_channels
        p = self.patch_size
        assert (
            x.shape[-1] % p == 0
        ), f"input size {x.shape[-1]}, must be divisible by patch size {p}"
        assert x.shape[-1] == x.shape[-2], "the input images must be squared"
        assert (
            x.shape[-3] == self.in_channels
        ), f"the number of channels in must be {self.in_channels}"
        h = w = int(x.shape[-1] / p)
        return rearrange(
            x, "... c (h p1) (w p2) -> ... (h w) (p1 p2 c)", h=h, w=w, p1=p, p2=p, c=c
        )

    def unpatchify(self, x):
        """
        x: (..., T, D)
        imgs: (..., C, H, W)
        """
        c = self.out_channels
        p = self.patch_size
        h = w = int(x.shape[-2] ** 0.5)
        assert h * w == x.shape[-2], "The number of patches must be a perfect square."

        imgs = rearrange(
            x, "... (h w) (p1 p2 c) -> ... c (h p1) (w p2)", h=h, w=w, p1=p, p2=p, c=c
        )
        return imgs

    def forward(self, x, t, sorted_indices, extra):
        """
        Forward pass of AR-DiT.
        x: (B, T, D) tensor of spatial inputs
        t: (B, T) tensor of diffusion timesteps for each token
        extra: dict of additional inputs, e.g., class labels
        """
        # embed x and add positional embeddings
        x = self.x_embedder(x) + self.pos_embed

        # Sort tokens by time (t=1 in front t=0 at the back) for training
        t_sorted = ARDiT.shuffle_tokens(sorted_indices, t)
        x_sorted = ARDiT.shuffle_tokens(
            sorted_indices.unsqueeze(-1).expand(-1, -1, x.shape[-1]), x
        )
        # t_sorted, sort_indices = torch.sort(t, dim=1, descending=True)
        # x_sorted = torch.gather(x, 1, sort_indices.unsqueeze(-1).expand(-1, -1, x.shape[-1]))

        # Get per-token time embeddings
        B, T, D = x_sorted.shape
        t_emb = self.t_embedder(t_sorted.flatten()).reshape(B, T, D)

        if self.num_classes is not None and "label" in extra:
            y = extra["label"]
            y_emb = self.y_embedder(y, self.training)
            c = t_emb + y_emb.unsqueeze(1)
        else:
            c = t_emb

        # Create attention mask for group causal attention
        mask = self.create_attention_mask(t_sorted)

        # Process through blocks
        for block in self.blocks:
            x_sorted = block(x_sorted, c, mask=mask)

        x_sorted = self.final_layer(x_sorted, c)

        # Unsort tokens back to original order
        x = ARDiT.unshuffle_tokens(
            sorted_indices.unsqueeze(-1).expand(-1, -1, x_sorted.shape[-1]), x_sorted
        )

        # If 1 then it means that token has not reached time =  1 and thus can be updated or be used for loss.
        update_mask = t < 1.0

        return x, update_mask

    @torch.no_grad()
    def sample(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        sort_indices: torch.Tensor,
        un_mask_columns: int,
        **extra,
    ) -> torch.Tensor:
        """
        Generate velocity field for autoregressive sampling in ARDiT.

        This is the core sampling method that:
        1. Processes only a subset of tokens (unmasked columns)
        2. Applies causal attention masking for autoregressive generation
        3. Computes velocity field for ODE integration
        4. Ensures tokens with t>=1 have zero velocity (already denoised)

        Detailed Steps:
        1. Embed patches and add positional embeddings
        2. Sort tokens according to generation order (sort_indices)
        3. Create conditioning (time + class embeddings)
        4. Mask to only process first 'un_mask_columns' tokens
        5. Apply causal attention mask (tokens can only attend to previous tokens)
        6. Process through transformer blocks to get velocity field
        7. Restore original token order
        8. Zero out velocity for fully denoised tokens (t>=1)

        Args:
            x (torch.Tensor): Input patches (B, T, D) where B=batch, T=tokens, D=patch_dim
            t (torch.Tensor): Timesteps for each token (B, T), values in [0,1]
            sort_indices (torch.Tensor): Generation order indices (B, T)
            un_mask_columns (int): Number of tokens to process (1 to T)
            **extra: Additional inputs like class labels, cfg_scale

        Returns:
            torch.Tensor: Velocity field (B, T, D) for ODE integration.
                Zero for tokens where t>=1 (already denoised)
        """

        # Validate input timesteps (must be in [0,1] range)
        assert torch.all(
            t <= 1.0
        ), f"All timesteps must be <= 1.0, but found max value: {t.max().item()}"

        # Validate tensor shapes match
        assert (
            t.shape == x.shape[:-1]
        ), f"t and x must have matching dimensions except the last one. t shape: {t.shape}, x shape: {x.shape}"

        # Initialize velocity field output
        vf_sorted = torch.zeros_like(x)
        B, T, D_in = x.shape

        # Step 1: Embed patches and add positional embeddings
        # Convert patch tokens to hidden representations
        x = self.x_embedder(x) + self.pos_embed
        B, T, D_hidden = x.shape

        # Step 2: Sort tokens according to generation order
        # This determines which tokens are processed first in autoregressive generation
        x_sorted = ARDiT.shuffle_tokens(
            sort_indices.unsqueeze(-1).expand(-1, -1, D_hidden), x
        )

        # Step 3: Create conditioning embeddings (time + class)
        # Time embeddings for each token's timestep
        t_emb = self.t_embedder(t.flatten()).reshape(B, T, D_hidden)

        # Add class embeddings if available
        if self.num_classes is not None and "label" in extra:
            y = extra["label"]
            y_emb = self.y_embedder(y, self.training)
            c = t_emb + y_emb.unsqueeze(1)  # Broadcast class embedding to all tokens
        else:
            c = t_emb

        # Step 4: Mask to only process first 'un_mask_columns' tokens
        # This implements the autoregressive constraint - only process available tokens
        x_masked = x_sorted[:, :un_mask_columns, ...]
        c_masked = c[:, :un_mask_columns, ...]
        t_masked = t[:, :un_mask_columns, ...]

        # Step 5: Create causal attention mask
        # Ensures tokens can only attend to previous tokens in generation order
        mask = self.create_attention_mask(t_masked)

        # Step 6: Process through transformer blocks
        # Apply autoregressive attention and compute velocity field
        for block in self.blocks:
            x_masked = block(x_masked, c_masked, mask=mask)
        vf_masked = self.final_layer(x_masked, c_masked)

        # Step 7: Place computed velocities back in sorted order
        vf_sorted[:, :un_mask_columns, ...] = vf_masked

        # Step 8: Restore original token order
        vf = ARDiT.unshuffle_tokens(
            sort_indices.unsqueeze(-1).expand(-1, -1, D_in), vf_sorted
        )

        # Step 9: Zero out velocity for fully denoised tokens (t>=1)
        # These tokens are already at the target and shouldn't change
        t_mask = t >= 1
        vf[t_mask.unsqueeze(-1).expand(-1, -1, D_in)] = 0

        # Final validation
        assert vf.shape == (
            B,
            T,
            D_in,
        ), "shape is not the same as the intial shape given"

        return vf

    def create_attention_mask(self, t_sorted: torch.Tensor) -> torch.Tensor:
        """
        Create attention mask for group causal attention.

        Attention rules:
        1. Any token can pay attention to past tokens (larger t, closer to t=1)
        2. Any token can pay attention to all tokens with the same time
        3. Any token can't pay attention to any token in the future (smaller t, closer to t=0)

        Args:
            t_sorted (torch.Tensor): Timesteps sorted in descending order, shape (B, T)

        Returns:
            torch.Tensor: Attention mask of shape (B, H, T, T) where:
                - 1 means attention is allowed
                - 0 means attention is blocked
                where B is the batch size, H is number of heads, and T is the number of tokens
        """
        B, T = t_sorted.shape

        # Vectorized mask creation: compare all pairs at once
        # t_sorted[:, None, :] has shape (B, 1, T) - "to" tokens (keys)
        # t_sorted[:, :, None] has shape (B, T, 1) - "from" tokens (queries)
        # Token j can attend to token k if t_sorted[k] >= t_sorted[j]
        mask = (
            t_sorted[:, None, :] >= t_sorted[:, :, None]
        ).float()  # Shape: (B, T, T)

        # Add head dimension and expand to (B, H, T, T)
        # All heads share the same mask within a batch
        mask = mask.unsqueeze(1).expand(B, self.num_heads, T, T)  # Shape: (B, H, T, T)

        return mask

    def batch_training(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generate diffusion timesteps for autoregressive batch training of AR-DiT.

        This method implements autoregressive batch training where:
        1. Tokens are shuffled
        2. A random fraction of tokens are set to timestep 1 (fully denoised/solved)
        3. The remaining tokens are divided into groups with the same timestep
        4. A random timestep is allocated to each group.

        This creates a structured autoregressive training pattern where:
        - Denoised tokens (t=1) can attend to all other denoised tokens
        - Noisy tokens (t<1) can attend to:
          * All tokens with t=1 (denoised tokens)
          * Tokens with the same timestep (bidirectional within group)
          * Tokens with larger timesteps (causal attention)
        - Noisy tokens cannot attend to tokens with smaller timesteps

        Args:
            x (torch.Tensor): Input tensor of shape (B, C, H, W) where:
                B: batch size
                C: number of channels
                H: height
                W: width

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
                - x (torch.Tensor): Patchified version of x with shape (B, T, D)
                - t (torch.Tensor): Timestep tensor of shape (B, T) with values in [0, 1]
                - shuffle_indices (torch.Tensor): Shuffle indices of shape (B, T)

        Raises:
            ValueError: If remaining tokens is less than or equal to 1.

        Example:
            For input with 6 patches and max_un_masked_ratio=0.33:

            Input patches: [0,1,2,3,4,5]

            Possible output timesteps (after sorting):
            [1,1,0.8,0.8,0.3,0.3]  # 2 denoised, 2 groups of 2 with same timestep
            [1,0.9,0.9,0.6,0.6,0.3]  # 1 denoised, 3 groups with different timesteps
        """
        # Convert input images to patches: (B, C, H, W) -> (B, T, D)
        x = self.patchify(x)
        B, T, D = x.shape
        device = x.device

        # Assert that we'll always have at least 2 remaining tokens in the worst case
        # Worst case: un_masked_ratio = max_un_masked_ratio
        max_unmasked_tokens = int(T * self.max_un_masked_ratio)
        min_remaining_tokens = T - max_unmasked_tokens
        assert min_remaining_tokens >= 2, (
            f"Configuration error: with T={T} tokens and max_un_masked_ratio={self.max_un_masked_ratio}, "
            f"the minimum remaining tokens ({min_remaining_tokens}) is less than 2. "
            f"Reduce max_un_masked_ratio or increase the number of patches."
        )

        # Step 1: Shuffle tokens for each batch element to avoid positional bias
        # Create shuffle indices for each batch element

        shuffle_indices = ARDiT.get_shuffled_indexes((B, T), dim=1, device=device)

        # Step 2: Randomly determine how many tokens should be fully denoised (t=1)
        # Each batch element gets a different masked ratio up to un_max_masked_ratio
        un_masked_ratio = torch.rand(B, device=device) * self.max_un_masked_ratio
        un_mask_tokens_num = torch.floor(
            T * un_masked_ratio
        ).long()  # Number of denoised tokens per batch

        # Step 3: Calculate remaining tokens that need random timesteps
        masked_token = T - un_mask_tokens_num  # Number of noisy tokens per batch

        # Step 4: Initialize timestep tensor
        t_shuffled = torch.zeros(B, T, device=device)

        # Step 5: Process each batch element independently
        for i in range(B):
            # Set the first mask_tokens_num tokens to 1 (fully denoised)
            t_shuffled[i, : un_mask_tokens_num[i].item()] = 1

            # For remaining tokens, create groups with the same timestep
            remaining_tokens = masked_token[i].item()
            if remaining_tokens > 1:
                # Randomly choose number of groups (1 to remaining tokens)
                num_groups = int(torch.randint(1, remaining_tokens, (1,)).item())

                # Generate random timesteps for each group (0 < t < 1)
                group_timesteps = torch.rand(num_groups, device=device)

                # Distribute tokens among groups
                tokens_per_group = remaining_tokens // num_groups
                extra_tokens = remaining_tokens % num_groups

                start_idx = un_mask_tokens_num[i].item()
                for j in range(num_groups):
                    # Calculate group size (some groups get +1 token if not evenly divisible)
                    group_size = tokens_per_group + (1 if j < extra_tokens else 0)
                    end_idx = start_idx + group_size

                    # Assign the same timestep to all tokens in this group
                    t_shuffled[i, start_idx:end_idx] = group_timesteps[j]
                    start_idx = end_idx
            else:
                raise ValueError(
                    f"Remaining tokens ({remaining_tokens}) must be greater than 1"
                )
        # Step 6: Unshuffle the timesteps to match original patch order
        t = ARDiT.unshuffle_tokens(shuffle_indices, t_shuffled)

        return x, t, shuffle_indices

    def auto_regressive_training(
        self, x: torch.Tensor, mode: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generate diffusion timesteps for causal attention training of AR-DiT.
        All token where t<1 are likely to have a different t thus no groups.

        0) Time Rand Mode:
            - Get your tokens and shuffle the positions
            - To a certain number of tokens a the beginning set t=1
            - All other tokens give a random t.
            - unshuffle the tokens

        1) Time Slope Mode:
            - Get your tokens and shuffle the positions
            - To a certain number of Tokens at the beginning set t=1
            - Get a random t
            - do linspace between t and 0 to all the remaining tokens without a time and one more so the last token does not get time =0
            - add the time
            - unshuffle the tokens

        The reason for having these two modes is because if we only had mode 0 then
        the first token which can only attent to itself and all token in t=1, would most likely have a high t.
        Mode 1 avoid this issue, but instead has the issue that all tokens follow a nice t pattern.

        Args:
            x (torch.Tensor): Input tensor of shape (B, C, H, W) where:
                B: batch size
                C: number of channels
                H: height
                W: width
            mode (int): Training mode selector. Defaults to 0.
                - 0: Time Rand Mode (random timesteps)
                - 1: Time Slope Mode (linear timesteps)

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
                - x (torch.Tensor): Patchified version of x with shape (B, T, D)
                - t (torch.Tensor): Timestep tensor of shape (B, T) with values in [0, 1]
                - shuffle_indices (torch.Tensor): Shuffle indices of shape (B, T)
        """

        # Convert input images to patches: (B, C, H, W) -> (B, T, D)
        x = self.patchify(x)
        B, T, D = x.shape
        device = x.device

        # Step 1: Shuffle tokens for each batch element to avoid positional bias
        # Create shuffle indices for each batch element

        shuffle_indices = ARDiT.get_shuffled_indexes((B, T), dim=1, device=device)

        # Step 2: Randomly determine how many tokens should be fully denoised (t=1)
        # Each batch element gets a different masked ratio up to max_masked_ratio
        un_masked_ratio = torch.rand(B, device=device) * self.max_un_masked_ratio
        un_mask_tokens_num = torch.floor(
            T * un_masked_ratio
        ).long()  # Number of denoised tokens per batch

        # Step 3: Calculate remaining tokens that need random timesteps
        masked_token = T - un_mask_tokens_num  # Number of noisy tokens per batch

        # Step 4: create t full with ones
        t_shuffled = torch.ones(B, T, device=device)

        # Step 5: add the random t to all the other tokens
        if mode == 0:
            for i in range(B):
                start_idx = un_mask_tokens_num[i].item()
                t_shuffled[i, start_idx:] = torch.rand(
                    masked_token[i].item(), device=device
                )

        if mode == 1:
            for i in range(B):
                start_idx = un_mask_tokens_num[i].item()
                t_init = torch.rand(1, device=device).item()
                steps = masked_token[i].item()
                t_row = torch.linspace(start=t_init, end=0, steps=steps + 1).to(device)
                t_shuffled[i, start_idx:] = t_row[:-1]

        # Step 6: Unshuffle the timesteps to match original patch order

        t = ARDiT.unshuffle_tokens(shuffle_indices, t_shuffled)
        return x, t, shuffle_indices

    def prepare_samples_for_training(
        self, samples: torch.Tensor, noise: torch.Tensor, path: object
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Prepare samples for training.

        Args:
            samples (torch.Tensor): Samples to prepare with shape (B, C, H, W).
            noise (torch.Tensor): Noise to use for training with shape (B, C, H, W).
            path (object): Path object to use for training (CondOTProbPath).

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
                - x_t (torch.Tensor): Prepared samples with shape (B, T, D)
                - u_t (torch.Tensor): Prepared velocities with shape (B, T, D)
                - t (torch.Tensor): Prepared timesteps with shape (B, T)
                - shuffle_indices (torch.Tensor): Shuffle indices with shape (B, T)
        """

        assert (
            noise.shape == samples.shape
        ), f"noise shape ({noise.shape}) and sample shape ({samples.shape}) do not match"

        if torch.rand(1) <= self.training_method_prob:
            mode = 0 if torch.rand(1) <= self.training_auto_regressive_mode_prob else 1
            samples, t, shuffle_indices = self.auto_regressive_training(
                samples, mode=mode
            )  # (B C H W -> B T D)
        else:
            samples, t, shuffle_indices = self.batch_training(samples)

        noise = self.patchify(noise)

        B, T, D = samples.shape

        t = rearrange(t, "B T -> (B T)")
        samples = rearrange(samples, "B T D -> (B T) D")
        noise = rearrange(noise, "B T D -> (B T) D")

        assert (
            noise.shape == samples.shape
        ), f"noise shape ({noise.shape}) and sample shape ({samples.shape}) do not match"

        path_sample = path.sample(t=t, x_0=noise, x_1=samples)
        x_t = path_sample.x_t
        u_t = path_sample.dx_t

        # Get back to shape B T D
        x_t = rearrange(x_t, "(B T) D -> B T D", B=B, T=T)
        u_t = rearrange(u_t, "(B T) D -> B T D", B=B, T=T)
        t = rearrange(t, "(B T) -> B T", B=B, T=T)

        assert x_t.shape == (B, T, D), "wrong shape for x_t"
        assert u_t.shape == (B, T, D), "wrong shape for u_t"
        assert t.shape == (B, T), "wrong shape for t"
        assert shuffle_indices.shape == (B, T), "wrong shape for indexes"

        return x_t, u_t, t, shuffle_indices

    @staticmethod
    def get_shuffled_indexes(
        size: tuple, dim: int, device: torch.device
    ) -> torch.Tensor:
        """
        Get the shuffled indexes for a given size and dimension.

        Args:
            size (tuple): The size of the tensor.
            dim (int): The dimension to shuffle.
            device (torch.device): The device to use.

        Returns:
            torch.Tensor: Shuffled indices with the same shape as size.
        """
        rand_floats = torch.randn(size, device=device)
        indices_argsort = rand_floats.argsort(dim=dim)

        return indices_argsort

    @staticmethod
    def shuffle_tokens(
        shuffle_indexes: torch.Tensor, source: torch.Tensor
    ) -> torch.Tensor:
        """
        Shuffle the time or masked tensor of shape (B, T) for a given source.

        Args:
            shuffle_indexes (torch.Tensor): The shuffled indexes.
            source (torch.Tensor): The source to shuffle.

        Returns:
            torch.Tensor: Shuffled tensor with the same shape as source.
        """
        x_shuffled = torch.zeros_like(source, dtype=source.dtype, device=source.device)
        x_shuffled.scatter_(1, shuffle_indexes, source)
        return x_shuffled

    @staticmethod
    def unshuffle_tokens(
        shuffle_indexes: torch.Tensor, shuffled_source: torch.Tensor
    ) -> torch.Tensor:
        """
        Unshuffle the time or masked tensor of shape (B, T) for a given source.

        Args:
            shuffle_indexes (torch.Tensor): The shuffled indexes.
            shuffled_source (torch.Tensor): The source to unshuffle.

        Returns:
            torch.Tensor: Unshuffled tensor with the same shape as shuffled_source.
        """
        return torch.gather(shuffled_source, 1, shuffle_indexes)

    @staticmethod
    def get_patch_num(input_size, patch_size):
        assert (
            input_size % patch_size == 0
        ), f" input size ({input_size}) must be divisible by patch size ({patch_size})"
        return int((input_size / patch_size) ** 2)


def ARDiT_XL_2(**kwargs):
    return ARDiT(depth=28, hidden_size=1152, patch_size=4, num_heads=16, **kwargs)


def ARDiT_L_2(**kwargs):
    return ARDiT(depth=24, hidden_size=1024, patch_size=4, num_heads=16, **kwargs)


def ARDiT_B_2(**kwargs):
    return ARDiT(depth=12, hidden_size=768, patch_size=4, num_heads=12, **kwargs)


def ARDiT_S_2(**kwargs):
    return ARDiT(depth=12, hidden_size=384, patch_size=4, num_heads=6, **kwargs)


ARDiT_models = {
    "ARDiT-XL/2": ARDiT_XL_2,
    "ARDiT-L/2": ARDiT_L_2,
    "ARDiT-B/2": ARDiT_B_2,
    "ARDiT-S/2": ARDiT_S_2,
}
