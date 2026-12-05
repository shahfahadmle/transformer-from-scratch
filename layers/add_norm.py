import torch
import torch.nn as nn
from layers.residual import ResidualConnection
from layers.layer_norm import LayerNorm

class AddNorm(nn.Module):
    def __init__(self,d_model:int,eps:float):
        super().__init__()
        self.d_model=d_model
        self.eps=eps
        self.residual=ResidualConnection()
        self.layernorm=LayerNorm(d_model,eps)
    def forward(self,x:torch.Tensor,sublayer_out:torch.Tensor):
        out=self.residual(x,sublayer_out)
        out=self.layernorm(out)
        return out



