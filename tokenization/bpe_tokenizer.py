from datasets import load_from_disk
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers, processors

dataset=load_from_disk('data/filter_data')
def batch_iterator(batch_size=1000):
    for i in range(0,len(dataset['train']),batch_size):
        batch=dataset['train'][i:i+batch_size]
        yield batch['en']+batch['ur']

tokenizer=Tokenizer(models.BPE(unk_token='<UNK>'))
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tokenizer.decoder = decoders.ByteLevel()
tokenizer.encode()

trainer= trainers.BpeTrainer(vocab_size=20000,
    min_frequency=2,
    special_tokens=["<PAD>", "<UNK>", "<SOS>", "<EOS>"],
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    
)
tokenizer.train_from_iterator(batch_iterator(), trainer=trainer)

tokenizer.post_processor = processors.TemplateProcessing(
    single="<SOS> $A <EOS>",
    special_tokens=[
        ("<SOS>", tokenizer.token_to_id("<SOS>")),
        ("<EOS>", tokenizer.token_to_id("<EOS>")),
    ],
)

tokenizer.save("bpe_en_ur.json")