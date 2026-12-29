import torch
import torch.nn as nn
import math
from einops import rearrange, einsum
import logging

def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    """
    Compute the softmax of a tensor along a specified dimension. With the subtraction of the maximum value for numerical stability.

    Args:
        x (torch.Tensor): Input tensor.
        dim (int): Dimension along which to compute the softmax.

    Returns:
        torch.Tensor: Softmax of the input tensor along the specified dimension.
    """

    logging.debug(x.shape)
    v_max =  torch.max(x, dim=dim, keepdim=True).values
    logging.debug(f"v_max.shape {v_max.shape}")
    
    v_subed = torch.exp(x - v_max)
    logging.debug(f"v_subed.shape {v_subed.shape}")
    sum = torch.sum(v_subed, dim=dim, keepdim=True)
    logging.debug(f"sum.shape {sum.shape}")

    return v_subed/sum


def main():
    x = torch.randn(2, 3, 4)
    for d in (2,1,0):
        assert torch.allclose(softmax(x, d), torch.softmax(x, d))

        
if __name__ == "__main__":
    logging.basicConfig(    
        level=logging.DEBUG,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    main()
