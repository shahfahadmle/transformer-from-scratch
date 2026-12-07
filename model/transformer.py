import torch
import torch.nn as nn 
from encoder.encoder import EncoderStack
from decoder.decoder_stack import DecoderStack
from embeddings.embedding import TokenEmbedding
from embeddings.positional_encoding import PositionalEncoding
from model.output_projection import LinearProjection

class Transformer(nn.Module):
    def __init__(self,src_vocab_size,tgt_vocab_size,d_model:int=512,
                 num_heads:int=8,num_layers:int=6,d_ff:int=2048,
                 max_len:int=128,dropout:float=0.1,eps=1e-5):
        
        super().__init__()
        self.src_token_embedding=TokenEmbedding(vocab_size=src_vocab_size,d_model=d_model)
        self.tgt_token_embedding=TokenEmbedding(vocab_size=tgt_vocab_size,d_model=d_model)
        self.positional_encoding=PositionalEncoding(d_model=d_model,max_len=max_len)
        self.encoder=EncoderStack(num_layers=num_layers,d_model=d_model,num_heads=num_heads,d_ff=d_ff,dropout=dropout,eps=eps)
        self.decoder=DecoderStack(num_layers=num_layers,d_model=d_model,num_heads=num_heads,d_ff=d_ff,dropout=dropout,eps=eps)
        self.output_proj=LinearProjection(d_model=d_model,vocab_size=tgt_vocab_size)

    def forward(self,src_ids:torch.Tensor,tgt_ids:torch.Tensor
                ,src_mask:torch.Tensor=None,tgt_mask:torch.Tensor=None):
        src_embedding=self.src_token_embedding(src_ids)
        src_pos=self.positional_encoding(src_embedding)
        encoder_output,encoder_weights=self.encoder(src_pos,src_mask)

        tgt_embedding=self.tgt_token_embedding(tgt_ids)
        tgt_pos=self.positional_encoding(tgt_embedding)
        decoder_output,_,_=self.decoder(tgt_pos,encoder_output,tgt_mask,src_mask)
        output=self.output_proj(decoder_output)
        return output

