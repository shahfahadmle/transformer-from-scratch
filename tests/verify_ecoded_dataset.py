from datasets import load_from_disk
from tokenization.seq_builder import  (sos_id,eos_id,pad_id,MAX_LEN)
dataset=load_from_disk('data/encoded')
print("loaded dataset....")
for split in dataset:
    print(f"\nChecking {split}........")
    for sample in dataset[split]:
        source=sample['input_ids']
        target=sample['target_ids']

        assert source[0]==sos_id
        assert target[-1]==eos_id

        assert source.count(sos_id)==1
        assert target.count(sos_id)==1
        assert source.count(eos_id)==1
        assert target.count(eos_id)==1

        assert pad_id not in source
        assert pad_id not in target

        assert len(source)<=MAX_LEN
        assert len(target)<=MAX_LEN
    print(f"{split} Passed......")
print(f"All encoded dataset passed ")