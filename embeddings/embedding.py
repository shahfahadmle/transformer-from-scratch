import torch
import torch.nn as nn 
class TokenEmbedding(nn.Module):
    def __init__(self,vocab_size,d_model):
        super().__init__()
        self.embedding=nn.Embedding(vocab_size,d_model)

    def forward(self,batch_token_ids):
        return self.embedding(batch_token_ids)


