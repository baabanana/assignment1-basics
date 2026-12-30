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


class TransformerBlock(torch.nn.Module):
    def __init__(self, 
                d_model: int,
                num_heads: int,
                d_ff: int,
                max_seq_len: int,
                theta: float,
                device: torch.device | None = None,
                dtype: torch.dtype | None = None):
        super().__init__()
        self.ln1 = RMSNorm(d_model=d_model, device=device, dtype=dtype)
        self.rope = RoPE(theta=theta, d_k=d_model // num_heads, max_seq_len=max_seq_len, device=device)
        self.attn = MultiHeadAttention(d_model=d_model, num_heads=num_heads, rope = self.rope, device=device, dtype=dtype)
        
        self.ln2 = RMSNorm(d_model=d_model, device=device, dtype=dtype)
        self.ffn = SwiGLU(d_model = d_model, d_ff = d_ff, device=device, dtype=dtype)

    def forward(self,x: torch.Tensor) -> torch.Tensor:
        x1 = x + self.attn(self.ln1(x))
        return x1 +  self.ffn(self.ln2(x1))



def main():
    block = TransformerBlock(d_model=8, num_heads=2, d_ff=32, max_seq_len=16, theta=10000)
    x = torch.randn(4, 5, 8)          # batch, seq_len, d_model
    x_before = x.clone()

    out = block(x)
    assert out.shape == x.shape, f"尺寸不对: {out.shape}"
    assert torch.equal(x, x_before), "输入 x 被改掉了"
    out.sum().backward()              # 梯度能不能传回去
    print("TransformerBlock ok:", out.shape)


if __name__ == "__main__":
    main()







