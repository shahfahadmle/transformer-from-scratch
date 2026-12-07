import torch
import torch.nn as nn 

class LinearProjection(nn.Module):
    def __init__(self,d_model:int,vocab_size:int):
        super().__init__()
        self.linear_projection=nn.Linear(d_model,vocab_size)

    def forward(self,x:torch.Tensor):
        logits=self.linear_projection(x)
        return logits
    

