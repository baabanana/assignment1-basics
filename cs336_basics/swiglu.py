import torch
import torch.nn as nn
from einops import rearrange, einsum
from cs336_basics.linear import Linear

class SwiGLU(nn.Module):
    def __init__(self, d_model:int, d_ff :int | None =  None, device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().__init__()

        if d_ff is None:
            d_ff = int(8*d_model/(3*64))*64
        self.n1 = Linear(out_features=d_ff,in_features =  d_model, device=device, dtype=dtype)
        self.n3 = Linear(out_features=d_ff,in_features =  d_model, device=device, dtype=dtype)
        self.n2 = Linear(out_features=d_model,in_features = d_ff, device=device, dtype=dtype)

    def forward(self,x: torch.Tensor) -> torch.Tensor:
        x1 = silu(self.n1(x))
        x2 = self.n3(x)
        return self.n2(x1*x2)

def silu(x: torch.Tensor) -> torch.Tensor:
    return x*torch.sigmoid(x)

