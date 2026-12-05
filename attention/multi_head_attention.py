import torch
import torch.nn as nn 
import torch.nn.functional as f
import math

class MultiHeadAttention(nn.Module):
    def __init__(self,d_model:int,num_heads:int,dropout:float=0.0):
        super().__init__()

        assert d_model%num_heads==0,"d_model should be divisiable by num_heads"
        self.num_heads=num_heads
        self.d_model=d_model
        self.dropout=nn.Dropout(dropout)
        self.head_dim=d_model//num_heads
        self.qkv=nn.Linear(d_model,3*d_model)
        self.out=nn.Linear(d_model,d_model)

    def forward(self,x:torch.Tensor,mask=None):
        B,T,D=x.shape
        qkv=self.qkv(x)
        qkv=qkv.reshape(B,T,3,self.num_heads,self.head_dim)
        qkv=qkv.permute(2,0,3,1,4)
        Q,K,V=qkv.unbind(0)
        scores=torch.matmul(Q,K.transpose(-2,-1))
        scores=scores/math.sqrt(self.head_dim)
        if mask is not None:
            scores=scores.masked_fill(mask==0,float('-inf'))
        attention=f.softmax(scores,dim=-1)
        attention=self.dropout(attention)
        context=torch.matmul(attention,V)
        context=context.transpose(1,2).contiguous().reshape(B,T,D)
        fianal_output=self.out(context)

        return fianal_output,attention
