import torch
from tokenization.seq_builder import pad_id as default_pad_id

def create_padding_mask(inputs_ids: torch.Tensor, pad_id: int = default_pad_id) -> torch.Tensor:
    mask = (inputs_ids != pad_id).to(torch.bool)[:, None, None, :]
    return mask

def create_casual_mask(seq_len: int, device: torch.device | None = None) -> torch.Tensor:
    mask = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))[None, None, :, :]
    return mask

def cross_attention_mask(source_ids: torch.Tensor, pad_id: int = default_pad_id) -> torch.Tensor:
    mask = create_padding_mask(inputs_ids=source_ids, pad_id=pad_id)
    return mask

def create_decoder_mask(target_ids: torch.Tensor, pad_id: int = default_pad_id) -> torch.Tensor:
    seq_len = target_ids.shape[1]
    pad_mask = create_padding_mask(target_ids, pad_id=pad_id)
    casual_mask = create_casual_mask(seq_len, device=target_ids.device)
    mask = pad_mask & casual_mask
    return mask

















