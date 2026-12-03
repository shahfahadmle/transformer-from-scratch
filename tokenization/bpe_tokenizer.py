from datasets import load_from_disk
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers, processors

dataset=load_from_disk('data/filter_data')
def batch_iterator(batch_size=1000):
    for i in range(0,len(dataset['train']),batch_size):
        batch=dataset['train'][i:i+batch_size]
        yield batch['en']+batch['ur']

tokenizer=Tokenizer(models.BPE(unk_token='<unk>'))
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tokenizer.decoder = decoders.ByteLevel()

trainer= trainers.BpeTrainer(vocab_size=20000,
    min_frequency=2,
    special_tokens=["<pad>", "<unk>", "<s>", "</s>"],
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
)
tokenizer.train_from_iterator(batch_iterator(), trainer=trainer)

tokenizer.post_processor = processors.TemplateProcessing(
    single="<s> $A </s>",
    special_tokens=[
        ("<s>", tokenizer.token_to_id("<s>")),
        ("</s>", tokenizer.token_to_id("</s>")),
    ],
)

tokenizer.save("bpe_en_ur.json")