import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch.utils.checkpoint import checkpoint


class FeedForwardNet(nn.Module):
    def __init__(self, d_model, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.SiLU(),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class ScaledDotProductAttention(nn.Module):
    def __init__(self, d_model, d_k, context_length):
        super().__init__()
        self.d_k = d_k
        self.Wq = nn.Linear(d_model, d_k, bias=False)
        self.Wk = nn.Linear(d_model, d_k, bias=False)
        self.Wv = nn.Linear(d_model, d_k, bias=False)
        # 掩码
        self.register_buffer('mask', torch.tril(torch.ones(context_length, context_length)))

    def forward(self, x):
        B, T, C = x.shape
        Q = self.Wq(x)
        K = self.Wk(x)
        V = self.Wv(x)

        attention = (Q @ K.transpose(-1, -2)) / math.sqrt(self.d_k)
        attention = attention.masked_fill(self.mask[:T, :T] == 0, float('-inf'))
        attention = F.softmax(attention, dim=-1)
        attention = attention @ V
        return attention


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, context_length, dropout):
        super().__init__()
        self.d_k = d_model // num_heads
        self.heads = nn.ModuleList([
            ScaledDotProductAttention(d_model, self.d_k, context_length)
            for _ in range(num_heads)
        ])
        self.projection_layer = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        output = torch.cat([head(x) for head in self.heads], dim=-1)
        output = self.projection_layer(output)
        output = self.dropout(output)
        return output


class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, context_length, dropout, use_gradient_checkpointing=False):
        super().__init__()
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.layer_norm1 = nn.LayerNorm(d_model)
        self.layer_norm2 = nn.LayerNorm(d_model)
        self.multihead_attention = MultiHeadAttention(d_model, num_heads, context_length, dropout)
        self.feed_forward_network = FeedForwardNet(d_model, dropout)

    def _attn_block(self, x):
        return self.multihead_attention(x)

    def _ffn_block(self, x):
        return self.feed_forward_network(x)

    def forward(self, x):
        if self.use_gradient_checkpointing and self.training:
            # 省显存：前向时不存中间激活，反向时重算
            x = x + checkpoint(self._attn_block, self.layer_norm1(x), use_reentrant=False)
            x = x + checkpoint(self._ffn_block, self.layer_norm2(x), use_reentrant=False)
        else:
            # 归一化 -> 注意力 -> 残差
            x = x + self.multihead_attention(self.layer_norm1(x))
            # 归一化 -> 前馈网络 -> 残差
            x = x + self.feed_forward_network(self.layer_norm2(x))
        return x


class Model(nn.Module):
    def __init__(self, max_token_value, d_model, num_blocks, num_heads, context_length, dropout, use_gradient_checkpointing=False):
        super().__init__()
        self.context_length = context_length
        self.d_model = d_model
        self.token_embedding_lookup_table = nn.Embedding(max_token_value, d_model)
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, context_length, dropout, use_gradient_checkpointing)
            for _ in range(num_blocks)
        ])
        self.finally_layer = nn.LayerNorm(d_model)
        self.model_out_linear_layer = nn.Linear(d_model, max_token_value)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        device = idx.device

        # 位置编码
        position_encoding_lookup_table = torch.zeros(self.context_length, self.d_model, device=device)
        position = torch.arange(0, self.context_length, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, self.d_model, 2).float() * (-math.log(10000.0) / self.d_model))
        position_encoding_lookup_table[:, 0::2] = torch.sin(position * div_term)
        position_encoding_lookup_table[:, 1::2] = torch.cos(position * div_term)
        position_embedding = position_encoding_lookup_table[:T, :]

        x = self.token_embedding_lookup_table(idx) + position_embedding

        for block in self.transformer_blocks:
            x = block(x)

        x = self.finally_layer(x)
        logits = self.model_out_linear_layer(x)

        if targets is not None:
            B, T, C = logits.shape
            logits = logits.reshape(B * T, C)
            targets = targets.reshape(B * T)
            loss = F.cross_entropy(logits, targets)
        else:
            loss = None

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=100):
        for _ in range(max_new_tokens):
            idx_crop = idx[:, -self.context_length:]
            logits, loss = self.forward(idx_crop)
            logits_last_timestep = logits[:, -1, :]
            probs = F.softmax(logits_last_timestep, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=-1)
        return idx
