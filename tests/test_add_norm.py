from layers import add_norm
import torch
model=add_norm.AddNorm(d_model=512,eps=1e-5)

x=torch.randn(2,64,512)
pred=model(x,x)
print(x.shape)
print(pred.shape)