import torch

def shift_target_sequence(target_ids:torch.Tensor):

    decoder_input=target_ids[:,:-1]
    label=target_ids[:,1:]

    return decoder_input,label
