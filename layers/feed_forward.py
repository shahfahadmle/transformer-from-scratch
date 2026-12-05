import torch
import torch.nn as nn

class FeedForward(nn.Module):
    def __init__(self,d_model:int=512,d_ff:int=2048):
        super().__init__()
        self.fc1=nn.Linear(d_model,d_ff)
        self.relu=nn.ReLU()
        self.fc2=nn.Linear(d_ff,d_model)
    def forward(self,x:torch.Tensor):
        x=self.relu(self.fc1(x))
        x=self.fc2(x)
        return x

model=FeedForward()
x=torch.randn(64,100,512)
pred=model(x)
print(f"Input shape :{x.shape}")
print(f"Output shape : {pred.shape}")
# print(f"hidden1 shape : {model.fc1.ndim}")
# print(f"hidden1 shape : {model.fc2.ndim}")
# print(f"relu shape : {model.relu.ndim}")
params=[sum(p.numel() for p in model.parameters())]
print(f"total Trainable Parameters :{params}")

