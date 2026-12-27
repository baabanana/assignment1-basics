import torch
import torch.nn as nn
from einops import rearrange, einsum

class Embedding(nn.Module):

    # def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None) Construct an
    # embedding module. This function should accept the following parameters:
    # num_embeddings: int  Size of the vocabulary
    # embedding_dim: int  Dimension of the embedding vectors, i.e., 𝑑model
    # device: torch.device | None = None  Device to store the parameters on
    # dtype: torch.dtype | None = None  Data type of the parameters
    def __init__(self, num_embeddings:int, embedding_dim:int, device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().__init__()
        self.embedding = nn.Parameter(
            torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype)
        )
        std = 1
        nn.init.trunc_normal_(self.embedding, mean=0.0, std=std, a=-3*std, b=3 * std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.embedding[x]