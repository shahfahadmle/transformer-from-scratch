import torch
from torch.nn.utils.rnn import pad_sequence
from training.attention_mask import (
    create_padding_mask,
    create_decoder_mask,
    cross_attention_mask
)


def padd_sequences(sequences: list[torch.Tensor | list[int]], pad_id: int) -> torch.Tensor:
    if not sequences:
        return torch.empty(0, dtype=torch.long)
    
    
    tensors = [
        seq if isinstance(seq, torch.Tensor) else torch.tensor(seq, dtype=torch.long)
        for seq in sequences
    ]
    return pad_sequence(tensors, batch_first=True, padding_value=pad_id)

def collate_batch(batch: torch.Tensor, pad_id: int = 0) -> dict[str, torch.Tensor]:
    source_seqs = [sample['input_ids'] for sample in batch]
    target_seqs = [sample['target_ids'] for sample in batch]
    source_pad=padd_sequences(source_seqs, pad_id)
    target_pad=padd_sequences(target_seqs, pad_id)
    encoder_mask=create_padding_mask(source_pad,pad_id=pad_id)
    decoder_mask=create_decoder_mask(target_pad,pad_id=pad_id)
    corss_attention_mask=cross_attention_mask(source_pad,pad_id=pad_id)
    return {
        'input_ids': source_pad,
        'target_ids': target_pad,
        "encoder_mask":encoder_mask,
        "decoder_mask":decoder_mask,
        "cross_attention_mask":corss_attention_mask
    }
