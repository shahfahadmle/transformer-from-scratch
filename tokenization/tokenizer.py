from .preprocess import TextProcessor
from .vocabulary import Vocabulary


class Tokenizer:
    def __init__(self,text:TextProcessor,vocab:Vocabulary):
        super().__init__()
        self.text_proc=text
        self.vocab=vocab

    def tokenize(self,text:str):
        text=self.text_proc.process(text)
        tokens=text.split()
        return tokens
    
    def encode(self,text):
        tokens=self.tokenize(text)
        return [self.vocab.get_id(token) for token in tokens]
    def decode(self,ids:list[int]):
        return " ".join(self.vocab.get_token(id) for id in ids)
        


    

