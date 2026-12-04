def pad_sequences(sequences:list[list[int]],
                  pad_id:int)->list[list[int]]:
    if not sequences:
        return []
    max_len=max(len(seq) for seq in sequences)
    padded_seqs=[]
    for seq in sequences:
        padding_len=max_len-len(seq)
        padded_seq=(seq+[pad_id]*padding_len)
        padded_seqs.append(padded_seq)
    return padded_seqs

def collate_batch(batch:list[dict],pad_id:int)->dict:
    source_seqs=[sample['input_ids'] for sample in batch]
    target_seqs=[sample['target_ids']for sample in batch]
    return {
        'input_ids':pad_sequences(source_seqs,pad_id),
        'target_ids':pad_sequences(target_seqs,pad_id)
    }

batch = [
    {
        "input_ids": [2, 10, 3],
        "target_ids": [2, 20, 21, 22, 3]
    },
    {
        "input_ids": [2, 11, 12, 13, 3],
        "target_ids": [2, 23, 3]
    }
]
print(collate_batch(batch,pad_id=0))