import torch
import torch.nn as nn

class ResidualConnection(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self,x:torch.Tensor,sublayer_out:torch.Tensor):
        assert x.shape==sublayer_out.shape,"shapes must match."
        out=x+sublayer_out
        return out

model=ResidualConnection()
x=torch.randn(2,3,100,requires_grad=True)
y=torch.randn(2,3,100,requires_grad=True)
out=model(x,y)

print(x.shape)
print(y.shape)
print(out.shape)