import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):

    def __init__(self,d_model: int,num_heads: int,dropout: float = 0.0):
        super().__init__()

        if d_model <= 0:
            raise ValueError("d_model must be positive")

        if num_heads <= 0:
            raise ValueError("num_heads must be positive")

        if d_model % num_heads != 0:
            raise ValueError(
                "d_model must be divisible by num_heads"
            )

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.num_heads = num_heads
        self.d_model = d_model
        self.head_dim = d_model // num_heads

        self.dropout = nn.Dropout(dropout)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)

        self.out = nn.Linear(d_model, d_model)

    def forward(self, query, key, value, mask=None):

        if query.ndim != 3 or key.ndim != 3 or value.ndim != 3:
            raise ValueError(
                "query, key and value must be 3D tensors"
            )

        B, Tq, D = query.shape
        Bk, Tk, Dk = key.shape
        Bv, Tv, Dv = value.shape

        if B != Bk or B != Bv:
            raise ValueError("Batch dimensions must match")

        if D != self.d_model or Dk != self.d_model or Dv != self.d_model:
            raise ValueError(
                "Feature dimensions must equal d_model"
            )

        if Tk != Tv:
            raise ValueError("Key and value sequence lengths must match" )
        Q = self.q_proj(query).reshape(
            B, Tq, self.num_heads, self.head_dim
        ).transpose(1, 2)

        K = self.k_proj(key).reshape(
            B, Tk, self.num_heads, self.head_dim
        ).transpose(1, 2)

        V = self.v_proj(value).reshape(
            B, Tv, self.num_heads, self.head_dim
        ).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1))
        scores = scores / math.sqrt(self.head_dim)

        if mask is not None:
            if mask.dtype != torch.bool:
                raise TypeError("mask must be a Boolean tensor")

            try:
                torch.broadcast_shapes(scores.shape, mask.shape)
            except RuntimeError as exc:
                raise ValueError(
                    "Mask is not broadcastable to attention scores"
                ) from exc

            mask = mask.to(device=scores.device)

            # True = allowed, False = blocked
            row_has_valid_key = mask.any(dim=-1, keepdim=True)

            scores = scores.masked_fill(~mask, float("-inf"))

            # Prevent softmax(-inf, -inf, ...) from producing NaNs
            scores = torch.where(
                row_has_valid_key,
                scores,
                torch.zeros_like(scores)
            )

            attention = F.softmax(scores, dim=-1)

            # Fully masked rows must have zero attention
            attention = attention * row_has_valid_key.to(
                dtype=attention.dtype
            )
        else:
            attention = F.softmax(scores, dim=-1)

        attention = self.dropout(attention)

        # Weighted sum of values
        context = torch.matmul(attention, V)

        # Merge attention heads
        context = context.transpose(1, 2).contiguous()
        context = context.reshape(B, Tq, D)

        output = self.out(context)

        return output, attention