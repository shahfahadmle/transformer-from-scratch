from datasets import load_from_disk,DatasetDict 
from tokenization.seq_builder import (apply_dataset,tokenizer)

pad_id=tokenizer.token_to_id("<PAD>")
if __name__=="__main__":
    dataset=load_from_disk('data/filter_data')
    encoded_dataset=dataset.map(apply_dataset,batched=False
                               )
    encoded_dataset.save_to_disk('data/encoded')

    print("\nExamples:")
    print(encoded_dataset['train'][:10])