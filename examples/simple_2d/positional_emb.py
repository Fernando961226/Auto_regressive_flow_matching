import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """
    Classic Sinusoidal Positional Encoding for Transformers (Batch-First).

    This module is designed for inputs with the shape [batch_size, seq_len, d_model].
    It injects information about the relative or absolute position of tokens
    in the sequence.

    Args:
        d_model (int): The dimensionality of the embeddings (and the model).
        max_len (int, optional): The maximum length of the input sequences.
                                 Defaults to 5000.
        dropout (float, optional): The dropout rate. Defaults to 0.1.
    """

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # --- Pre-compute the Positional Encoding Matrix ---

        # Create a tensor for position indices: [0, 1, 2, ..., max_len-1]
        position = torch.arange(max_len).unsqueeze(1)  # Shape: [max_len, 1]

        # Create the denominator term for the sine/cosine functions.
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )

        # Initialize the positional encoding matrix
        # Shape is [1, max_len, d_model] to be easily broadcastable to the batch dimension.
        pe = torch.zeros(1, max_len, d_model)

        # Apply sine to even indices
        pe[0, :, 0::2] = torch.sin(position * div_term)

        # Apply cosine to odd indices
        pe[0, :, 1::2] = torch.cos(position * div_term)

        # Register 'pe' as a buffer. It's part of the module's state but not a parameter.
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Adds positional encoding to the input tensor.

        Args:
            x (torch.Tensor): The input tensor.
                              Shape: [batch_size, sequence_length, d_model]

        Returns:
            torch.Tensor: The input tensor with positional information added.
                          Shape: [batch_size, sequence_length, d_model]
        """
        # The input x has shape [batch_size, seq_len, d_model].
        # self.pe has shape [1, max_len, d_model].
        # We slice pe to match the input's sequence length and add it.
        # Broadcasting handles the batch dimension automatically.
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


# --- Example Usage ---
if __name__ == "__main__":
    d_model = 512
    seq_len = 100
    batch_size = 32  # Note: batch is now the first dimension

    # 1. Create a dummy input tensor with shape [batch_size, seq_len, d_model]
    dummy_embeddings = torch.rand(batch_size, seq_len, d_model)

    # 2. Initialize the PositionalEncoding module
    pos_encoder = PositionalEncoding(d_model=d_model, max_len=5000)

    # 3. Apply positional encoding
    output_with_pos = pos_encoder(dummy_embeddings)

    print(f"Shape of input embeddings: {dummy_embeddings.shape}")
    print(f"Shape of output with positional encoding: {output_with_pos.shape}")

    # The output shape should be the same as the input shape
    assert dummy_embeddings.shape == output_with_pos.shape
    print("\nShapes match successfully!")
