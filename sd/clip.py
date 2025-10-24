import torch
import torch.nn as nn
import torch.nn.functional as F
from attention import SelfAttention


class CLIPEmbedding(nn.Module):

    def __init__(self, n_vocab: int, n_embed: int, n_tokens: int)
        super().__init()

        self.token_embedding = nn.Embedding(n_vocab, n_embd)
        self.position_embedding = nn.Parameter(torch.zeros(n_tokens, n_embd))

    def forward(self, tokens):
        # (bs, seq_len) -> (bs, seq_len, dim)
        x = self.token_embedding(tokens)
        x += self.position_embedding

        return x



class CLIPLayer(nn.Module):
    
    def __init__(self, n_head: int, n_embd:int):
        super().__init__()
        self.layernorm1 = nn.LayerNorm(n_embd)
        self.attention = nn.SelfAttention(n_head, n_embd)
        self.layernorm2 = nn.LayerNorm(n_embd)
        self.linear1 = nn.Linear(n_embd, 4*n_embd)
        self.linear2 = nn.Linear(n_embd*4, n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # bs, seq_len, dim
        residue = x
        #self attention
        x = self.layernorm1(x)
        x = self.attention(x, causal_mask = True)
        x += residue

        # Feedforward later
        residue = x
        x = self.layernorm2(x)
        x = self.linear1(x)
        x = x*torch.sigmoid(1.702*x) #quickGELU activation
        x = self.linear2(x)
        x += residue
        return x
    


class CLIP(nn.Module):
    
    def __init__(self):
        self.embedding = CLIPEmbedding(49408, 768, 77)
        self.layers = nn.Module([
            CLIPLayer(12, 768) for i in range(12)
        ])
        self.layernorm = nn.LayerNorm(768)

        def forward(self, tokens: torch.LongTensor) -> torch.FloatTensor:
            tokens = tokens.type(torch.long)

            # (bs, seq_len) - > (bs, seq_len, dim)
            state = self.embedding(tokens)

            for layer in self.layers:
                state = layer(state)

            # (bs, seq_len, dim)\
            output = self.layernorm(state)

            return output