import torch
from torch import nn
from torch.nn import functional as F
import math

 
class SelfAttention(nn.Module):
    def __init__(self, n_heads: int, d_embed: int, in_proj_bias=True, out_proj_bias=True):
        super().__init__()

        self.in_proj = nn.Linear(d_embed, 3*d_embed, bias = in_proj_bias)
        self.out_proj = nn.Lniear(d_embed, d_embed, bias = out_proj_bias)
        self.n_heads - n_heads
        self.d_head = d_embed // n_heads

    def forward(self, x: torch.Tensor, causal_mask = False):
        # x: (B, Seq_len, Dim)

        input_shape = x.shape
        batch_size, sequence_len, embed_dim = input_shape

        interim_shape = (batch_size, sequence_len, self.n_heads, self.d_head)

        # (B, Seq_len, Dim) -> (B, Seq_len, 3*Dim) -> 3 tensors of shape (B, Seq_len, Dim)
        q, k, v = self.in_proj(x).chunk(3, dim=-1)

        # (B, Seq_len, Dim) -> (B, Seq_len, n_heads, d_head) -> (B, n_heads, Seq_len, d_head)
        q = q.view(interim_shape).transpose(1,2)
        k = k.view(interim_shape).transpose(1,2)
        v = v.view(interim_shape).transpose(1,2)

        # (B, n_heads, Seq_len, Seq_len)
        attn_w = q @ k.transpose(-1,-2)
        if causal_mask:
            #maks upper triangular part of the attn_w matrix
            mask = torch.ones_like(attn_w, dtype=torch.bool).triu(1)
            attn_w.masked_fill_(mask, -torch.inf)
        
        attn_w = math.sqrt(self.d_head)
        attn_w = F.softmax(attn_w)

        # (B, n_heads, Seq_len, Seq_len) @ (B, n_heads, Seq_len, d_head) -> (B, n_heads, Seq_len, d_head)
        attn_out = attn_w @ v
        
        # (B, n_heads, Seq_len, d_head) -> (b, Seq_len, n_heads, d_head)
        attn_out = attn_out.transpose(1,2)
        attn_out = attn_out.reshape(input_shape)
        attn_out = self.out_proj(attn_out)

        # (B, Seq_len, Dim)
        return attn_out
    

class CrossAttention(nn.Module):

    def __init__(self, n_heads:int, d_embed:int, d_cross:int, in_proj_bias = True, out_proj_bias = True):
        super().__init__()
        self.q_proj = nn.Linear(d_embed, d_embed, bias  = in_proj_bias)
        self.k_proj = nn.Linear(d_cross, d_embed, bias = in_proj_bias)
        self.v_proj = nn.Linear(d_cross, d_embed, bias = in_proj_bias)
        self.out_proj = nn.Linear(d_embed, d_embed,bias = in_proj_bias)
        self.n_heads = n_heads
        self.d_head = d_embed // n_heads

    def forward(self, x, y):
        # x: latent: bs, seq_len_q, dim_q
        # y: context: bs, seq_len_KV, dim_kv = bs, 77, 768

        input_shape = x.shape
        batch_size, seq_len, d_embed = input_shape

        interim_shape = (batch_size, -1, self.n_heads, self.d_head)

        #multiply query by Wq
        q = self.q_proj(x)
        k = self.k_proj(y)
        v = self.v_proj(y)

        q = q.view(interim_shape).transpose(1,2)
        k = k.view(interim_shape).transpose(1,2)
        v = v.view(interim_shape).transpose(1,2)

        weight = q @ k.transpose(-1, -2)
        weight /= math.sqrt(self.d_head)
        weight = F.softmax(weight, dim=-1)

        output = weight @ v
        output = output.view(input_shape)
        output = self.out_proj(output)
        return output