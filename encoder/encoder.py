from encoder.encoder_layer import Encoder
import torch
import torch.nn as nn 

class EncoderStack(nn.Module):
    def __init__(self,num_layers:int,d_model:int,num_heads:int,d_ff:int,dropout:float=0.1,eps:float=1e-5):
        super().__init__()
        if num_layers<=0:
            raise ValueError("Num layers cannot be zeros.")
        self.layers=nn.ModuleList([Encoder(d_model=d_model,num_heads=num_heads,d_ff=d_ff,dropout=dropout,eps=eps) for _ in range(num_layers)])

    def forward(self,x:torch.Tensor,mask:torch.tensor):
        all_attention_weights=[]
        for layer in self.layers:
            x,attention_weight=layer(x,mask)
            all_attention_weights.append(attention_weight)
        return x,all_attention_weights


