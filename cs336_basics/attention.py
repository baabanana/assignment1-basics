import torch
import torch.nn as nn
import math
from einops import rearrange, einsum
import logging
from cs336_basics.softmax import softmax

def scaled_dot_product_attention(Q: torch.Tensor, 
                                 K: torch.Tensor,
                                 V: torch.Tensor,
                                 mask: torch.Tensor | None = None) -> torch.Tensor:
    #防止广播

    assert Q.shape[-1] == K.shape[-1], f"d_k 不一致: Q {Q.shape}, K {K.shape}"
    assert K.shape[-2] == V.shape[-2], f"seq_len 不一致: K {K.shape}, V {V.shape}"
    d_k= K.shape[-1]
    seq_len = K.shape[-2]
    attention_scores = einsum(Q, K, "... seq_len_q d_k, ... seq_len_k d_k -> ... seq_len_q seq_len_k")/math.sqrt(d_k)

    # if mask==None:
    #     mask = torch.tril(torch.ones(seq_len,seq_len, dtype = torch.bool))
    if mask is not None:
        attention_scores = attention_scores.masked_fill(~mask, float("-inf"))

    score = softmax(x = attention_scores, dim = -1)

    # 大错特错: 同一个张量里两个维度同名，意思是"这两个下标必须相等"，也就是只取对角线。
    # return einsum(score,V ,"... seq_len seq_len, ... seq_len d_k -> ... seq_len d_k" )
    return einsum(score,V ,"... seq_len_q seq_len_k, ... seq_len_k d_v -> ... seq_len_q d_v" )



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