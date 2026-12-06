import torch
import torch.nn as nn

from decoder.decoder_layer import Decoder

class DecoderStack(nn.Module):
    def __init__(self,num_layers: int,d_model: int,num_heads: int,
        d_ff: int,dropout: float = 0.1,eps: float = 1e-5):
        super().__init__()

        if num_layers <= 0:
            raise ValueError("num_layers must be positive")

        self.layers = nn.ModuleList([Decoder(d_model=d_model,num_heads=num_heads,
                d_ff=d_ff,dropout=dropout,eps=eps)
            for _ in range(num_layers)])

    def forward(self,x: torch.Tensor,encoder_output: torch.Tensor,
        target_mask: torch.Tensor = None,source_mask: torch.Tensor = None):

        all_self_attention_weights = []
        all_cross_attention_weights = []

        for layer in self.layers:
            (x,self_attention_weights,cross_attention_weights) = layer(
                x=x,
                encoder_output=encoder_output,
                target_mask=target_mask,
                source_mask=source_mask
            )

            all_self_attention_weights.append(
                self_attention_weights
            )

            all_cross_attention_weights.append(
                cross_attention_weights
            )

        return (
            x,
            all_self_attention_weights,
            all_cross_attention_weights
        )