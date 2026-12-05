import torch
import torch.nn as nn

class LayerNorm(nn.Module):
    def __init__(self,d_model,eps=1e-5):
        super().__init__()
        self.eps=eps
        self.gamma=nn.Parameter(torch.ones(d_model))
        self.beta=nn.Parameter(torch.zeros(d_model))

    def forward(self,x):
        dim=x.size(-1)
        mean=torch.mean(x,dim=-1,keepdim=True)
        var=torch.var(x,dim=-1,keepdim=True,unbiased=False)
        normalized=(x-mean)/torch.sqrt(var+self.eps)

        out=self.gamma*normalized+self.beta
        return out
