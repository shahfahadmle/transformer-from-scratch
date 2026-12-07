import torch
import torch.nn as nn 

class TranslationLoss(nn.Module):
    def __init__(self,pad_id:int):
        super().__init__()
        self.loss=nn.CrossEntropyLoss(ignore_index=pad_id)
    def forward(self,logits:torch.Tensor,target_label):
        B,T,V=logits.shape

        logits=logits.reshape(B*T,V)
        target_label=target_label.reshape(B*T)

        loss=self.loss(logits,target_label)

        return loss
    