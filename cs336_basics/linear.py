import torch
import torch.nn as nn
import math
from einops import rearrange, einsum

class Linear(nn.Module):
    
    def __init__(self, in_features:int, out_features:int, device: torch.device | None = None, dtype: torch.dtype | None = None):
        #     Construct a linear 
        # transformation module. This function should accept the following parameters:
        # in_features: int  final dimension of the input
        # out_features: int  final dimension of the output
        # device: torch.device | None = None  Device to store the parameters on
        # dtype: torch.dtype | None = None  Data type of the parameters
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features, device=device, dtype=dtype)
        )
        std = math.sqrt(2 / (out_features + in_features))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return einsum(x, self.weight, "... d_in, d_out d_in -> ... d_out")
        
        