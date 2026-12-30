from __future__ import annotations

import os
from collections.abc import Iterable
from typing import IO, Any, BinaryIO

import numpy.typing as npt
import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

from cs336_basics.pretokenization import train_bpe
from cs336_basics.tokenizer import Tokenizer
from cs336_basics.linear import Linear
from cs336_basics.embedding import Embedding
from cs336_basics.rmsnorm import RMSNorm
from cs336_basics.swiglu import SwiGLU, silu
from cs336_basics.rope import RoPE
from cs336_basics.softmax import softmax
from cs336_basics.attention import scaled_dot_product_attention, MultiHeadAttention
from cs336_basics.transformer import TransformerBlock

class TransformerLM(torch.nn.Module):
    def __init__(self, 
                vocab_size: int,
                context_length: int,
                d_model: int,
                num_layers: int,
                num_heads: int,
                d_ff: int,
                rope_theta: float,
                device: torch.device | None = None,
                dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.embedding = Embedding(num_embeddings=vocab_size, embedding_dim=d_model, **kwargs)
        self.transformer_blocks = torch.nn.ModuleList([
            TransformerBlock(d_model=d_model, num_heads=num_heads, d_ff=d_ff, max_seq_len=context_length, theta=theta, **kwargs)
        ])
        self.ln_final = RMSNorm(d_model=d_model, **kwargs)
        self.output_proj = Linear(in_features=d_model, out_features=vocab_size, **kwargs)

