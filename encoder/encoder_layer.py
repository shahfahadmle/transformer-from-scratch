import torch 
import torch.nn as nn
from layers.add_norm import AddNorm
from layers.feed_forward import FeedForward
from attention.multi_head_attention import MultiHeadAttention

class Encoder(nn.Module):
    def __init__(self,d_model:int=512,num_heads:int=8,d_ff:int=2048,dropout:float=0.1,eps:float=1e-5):
        super().__init__()
        self.attention=MultiHeadAttention(d_model=d_model,num_heads=num_heads,dropout=dropout)
        self.addnorm1=AddNorm(d_model=d_model,eps=eps)
        self.feedforward=FeedForward(d_model=d_model,d_ff=d_ff)
        self.addnorm2=AddNorm(d_model=d_model,eps=eps)
    def forward(self,x:torch.Tensor,mask:torch.Tensor=None):

        attention_out,attention_weight=self.attention(query=x,key=x,value=x,mask=mask)
        out=self.addnorm1(x,attention_out)
        ff_out=self.feedforward(out)
        output=self.addnorm2(out,ff_out)
        

        return output,attention_weight


