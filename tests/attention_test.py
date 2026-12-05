from attention.multi_head_attention import MultiHeadAttention
import torch

x=torch.randn(2,10,512)
num_heads=4
head_dim=64
model=MultiHeadAttention(512,num_heads,dropout=0.5)
output=model(x)