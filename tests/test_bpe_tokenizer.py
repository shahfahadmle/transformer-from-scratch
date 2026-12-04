from tokenizers import Tokenizer

tokenizer=Tokenizer.from_file('tokenization/bpe_en_ur.json')

tokenizer.enable_padding(pad_id=tokenizer.token_to_id('<PAD>'),pad_token="<PAD>",length=128)
tokenizer.enable_truncation(max_length=128)

output = tokenizer.encode_batch(["Hello world!", "آپ کیسے ہیں؟"])


for enc in output:
    print("IDs:", enc.ids[:10])
    print("Tokens:", enc.tokens[:10])
    print("Decoded:", tokenizer.decode(enc.ids))