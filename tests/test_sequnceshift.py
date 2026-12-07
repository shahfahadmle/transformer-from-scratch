import torch
from training.sequence_shift import shift_target_sequence
tgt_ids=torch.tensor([
    [2,10,20,30,3],
    [2,40,50,3,0]
])

d_input,label=shift_target_sequence(tgt_ids)
print(f"Orignal Tesnor : {tgt_ids}")
print(f"Dcoder input : {d_input}")
print(f"decoder label : {label}")