from tokenization.tokenizer import Tokenizer
from tokenization.vocabulary import Vocabulary
from tokenization.preprocess import TextProcessor
text_proc=TextProcessor()
text="Hey i love ml"
vocab=Vocabulary()
tknizer=Tokenizer(text=text_proc,vocab=vocab)
tokens=tknizer.tokenize(text)
token_id=tknizer.encode(text)
tokens_back=tknizer.decode(token_id)
print("Tokens:", tokens)
print("Token IDs:", token_id)
print("reconstructed tokens : ",tokens_back)
