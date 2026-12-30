import torch
import torch.nn as nn
import math
from einops import rearrange, einsum

class RoPE(nn.Module):
    # declaration of sin_table and cos_table as class attributes
    # for we use register_buffer to creare them later.
    sin_table: torch.Tensor
    cos_table: torch.Tensor

    def __init__(self, theta: float, d_k: int, max_seq_len: int, device: torch.device | None = None):
        super().__init__()
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        self.generate_theta()

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        x = rearrange(x, "... (pair two) -> ... pair two", two=2)
        x0 = self.cos_table[token_positions]*x[...,0] - self.sin_table[token_positions]*x[...,1]
        x1 = self.sin_table[token_positions]*x[...,0] + self.cos_table[token_positions]*x[...,1]
        return rearrange(torch.stack([x0, x1], dim=-1),"... pair two -> ... (pair two) ", two=2)

    def generate_theta(self, device: torch.device | None = None):
        # for each token, for d_k/2 d_model, each has one table of sin and one table of cos

        sin_table = torch.zeros(self.max_seq_len, self.d_k // 2, device=device) # no self, only use local
        cos_table = torch.zeros(self.max_seq_len, self.d_k // 2, device=device)

        # for i in range(self.max_seq_len):
        #     for k in range(1, self.d_k // 2+1):
        #         sigma = self.theta**((2*k-2)/self.d_k)
        #         angle = i* (1/sigma)
        #         sin_table[i, k-1] = math.sin(angle) 
        #         cos_table[i, k-1] = math.cos(angle)

        #  a more eligent way to replace the  i* (1/sigma), for i only related to i, (1/sigma) only related to k
        k = torch.arange(1, self.d_k // 2 + 1, dtype=torch.float32, device=device)
        sigma = self.theta ** ((2 * k - 2) / self.d_k)
        i = torch.arange(self.max_seq_len, dtype=torch.float32, device=device)

        angle = torch.einsum('i,k->ik', i, 1/sigma)
        sin_table = torch.sin(angle)
        cos_table = torch.cos(angle)

        self.register_buffer("sin_table", sin_table, persistent=False)
        self.register_buffer("cos_table", cos_table, persistent=False)


if __name__ == "__main__":
    import math
    torch.set_printoptions(precision=4, sci_mode=False)

    theta, d_k, n = 10000, 4, 4
    rope = RoPE(theta, d_k, n)
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])     # 1 个 token
    y = torch.tensor([[2.0, 0.0, 1.0, -1.0]])    # 另一个 token

    def angle(i, k):                             # 讲义的角度公式，k 从 1 开始
        return i / theta ** ((2 * k - 2) / d_k)

    print("===== 1. 表 =====")
    print("cos 表尺寸:", rope.cos_table.shape)
    for i in range(n):
        print(f"i={i}")
        print("  cos 你的:", rope.cos_table[i])
        print("  cos 公式:", torch.tensor([math.cos(angle(i, k)) for k in (1, 2)]))
        print("  sin 你的:", rope.sin_table[i])
        print("  sin 公式:", torch.tensor([math.sin(angle(i, k)) for k in (1, 2)]))

    print("===== 2. 旋转 =====")
    print("原来的 x:", x)
    for i in range(n):
        result = []
        for k in (1, 2):
            c, s = math.cos(angle(i, k)), math.sin(angle(i, k))
            x1, x2 = x[0, 2*k-2].item(), x[0, 2*k-1].item()
            result += [c*x1 - s*x2, s*x1 + c*x2]
        print(f"i={i}")
        print("  你的:", rope(x, torch.tensor([i])))
        print("  公式:", torch.tensor([result]))

    print("===== 3. 长度（每行都应该一样）=====")
    print("原来:", x.norm().item())
    for i in range(n):
        print(f"i={i}:", rope(x, torch.tensor([i])).norm().item())

    print("===== 4. 点积（距离相同，结果应该相同）=====")
    for i, j in [(1, 0), (2, 1), (3, 2), (2, 0), (3, 1)]:
        score = (rope(x, torch.tensor([i])) * rope(y, torch.tensor([j]))).sum()
        print(f"i={i}, j={j}, 距离={i-j}:", score.item())