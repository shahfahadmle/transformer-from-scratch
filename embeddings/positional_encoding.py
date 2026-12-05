import torch
import math
import torch.nn as nn 

class PositionalEncoding(nn.Module):
    def __init__(self,d_model,max_len,base=10000.0):
        super().__init__()
        pe=torch.zeros(max_len,d_model)
        position=torch.arange(max_len,dtype=torch.float32).unsqueeze(1)
        div_term=torch.exp(torch.arange(0,d_model,2).float()*(-math.log(base)/d_model))

        pe[:,0::2]=torch.sin(position*div_term)
        pe[:,1::2]=torch.cos(position*div_term[:pe[:,1::2].shape[1]])
        pe=pe.unsqueeze(0)
        self.register_buffer('pe',pe)

    def forward(self,x):
        seq_len=x.size(1)
        out=x+self.pe[:,:seq_len,:]
        return out


pe=PositionalEncoding(d_model=512,max_len=128)
out=pe(torch.randn(3,5,512))  
print(out.shape) 


















   