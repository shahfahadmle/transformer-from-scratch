import torch 
import torch.nn as nn 
from layers.add_norm import AddNorm
from layers.feed_forward import FeedForward
from attention.multi_head_attention import MultiHeadAttention

class Decoder(nn.Module):
    def __init__(self,d_model:int,num_heads:int,d_ff:int,dropout:float=0.1,eps:float=1e-5):
        super().__init__()
        self.self_attention=MultiHeadAttention(d_model=d_model,num_heads=num_heads,dropout=dropout)
        self.cross_attention=MultiHeadAttention(d_model=d_model,num_heads=num_heads,dropout=dropout)
        self.addnorm1=AddNorm(d_model=d_model,eps=eps)
        self.feedforward=FeedForward(d_model=d_model,d_ff=d_ff)
        self.addnorm2=AddNorm(d_model=d_model,eps=eps)
        self.addnorm3=AddNorm(d_model=d_model,eps=eps)

    def forward(self,x:torch.Tensor,encoder_output:torch.Tensor,
                source_mask:torch.Tensor=None,target_mask:torch.Tensor=None):
        self_attn_out,self_attn_weights=self.self_attention(query=x,key=x,
                                                      value=x,mask=target_mask)
        out1=self.addnorm1(x,self_attn_out)
        corss_attn_out,cross_attn_weights=self.cross_attention(query=out1,key=encoder_output,
                                                              value=encoder_output,mask=source_mask)
        out2=self.addnorm2(out1,corss_attn_out)
        ff_out=self.feedforward(out2)
        output=self.addnorm3(out2,ff_out)

        return (output,self_attn_weights,cross_attn_weights)