import torch
import torch.nn as nn
import math
from einops import rearrange, einsum
import logging
from cs336_basics.softmax import softmax
from cs336_basics.rope import RoPE
from cs336_basics.linear import Linear
from jaxtyping import Bool, Float, Int

class MultiHeadAttention(nn.Module):
    def __init__(self, 
                 d_model: int, 
                 num_heads: int, 
                 device=None, 
                 dtype=None, 
                 rope: RoPE | None = None,
                 ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = int(d_model // num_heads)
        assert d_model % num_heads == 0, "d_model And num_heads not match"

        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)

        self.PE = rope

        
    def forward(self, 
                x:torch.Tensor, 
                token_positions: Int[torch.Tensor, " ... sequence_length"] | None = None,)-> torch.Tensor:
        # prepare Q, K, V
        assert x.shape[-1]==self.d_model, f"param 不一致: x {x.shape}, d_model {self.d_model}"
        Q=self.q_proj.forward(x)
        K=self.k_proj.forward(x)
        V=self.v_proj.forward(x)

        #seperate heads
        Q = rearrange(Q, "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k", num_heads=self.num_heads)
        K = rearrange(K, "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k", num_heads=self.num_heads)
        V = rearrange(V, "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k", num_heads=self.num_heads)

        # RoPE Q and K
        seq_len = Q.shape[-2]
        if self.PE is not None:
            if token_positions is None:
                token_positions = torch.arange(seq_len, device=x.device)
            Q = self.PE.forward(Q, token_positions)
            K = self.PE.forward(K, token_positions)

        # Create a causal mask
        mask = torch.tril(torch.ones(seq_len,seq_len, dtype = torch.bool, device=x.device))

        # dot
        attention_output = scaled_dot_product_attention(Q, K, V, mask=mask)
        # merge heads
        attention_output = rearrange(attention_output, "... num_heads seq_len d_k -> ... seq_len (num_heads d_k)", num_heads=self.num_heads)

        # final
        return self.output_proj.forward(attention_output)

def scaled_dot_product_attention(Q: torch.Tensor, 
                                 K: torch.Tensor,
                                 V: torch.Tensor,
                                 mask: torch.Tensor | None = None) -> torch.Tensor:
    #防止广播

    assert Q.shape[-1] == K.shape[-1], f"d_k 不一致: Q {Q.shape}, K {K.shape}"
    assert K.shape[-2] == V.shape[-2], f"seq_len 不一致: K {K.shape}, V {V.shape}"
    d_k= K.shape[-1]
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

    att = MultiHeadAttention(
        d_model=6, num_heads = 2
    )

    att = MultiHeadAttention(d_model=8, num_heads=2)
    x = torch.randn(4, 5, 8)          # batch, seq_len, d_model
    out = att(x)
    assert out.shape == x.shape, f"尺寸不对: {out.shape}"
    print("尺寸 ok:", out.shape)

    rope = RoPE(theta=10000, d_k=4, max_seq_len=512)
    att = MultiHeadAttention(d_model=8, num_heads=2, rope=rope)

    # 1. 只改最后一个 token，前面的输出不应该变
    x2 = x.clone()
    x2[:, -1] = torch.randn(4, 8)
    assert torch.allclose(att(x)[:, :-1], att(x2)[:, :-1], atol=1e-5), "看到未来了"

    # 2. 自动生成的位置和手动传的位置，结果应该一样
    assert torch.allclose(att(x), att(x, torch.arange(5)), atol=1e-5), "RoPE 被跳过了"
    print("mask 和 RoPE ok")


    

        
if __name__ == "__main__":
    logging.basicConfig(    
        level=logging.DEBUG,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    main()