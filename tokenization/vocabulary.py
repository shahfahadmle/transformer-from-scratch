from typing import Iterable
import json
from pathlib import Path

class Vocabulary:
    def __init__(self) -> None:
        self.token_to_id:dict[str,int]={}
        self.id_to_token:dict[int,str]={}
        self.token_counts:dict[str,int]={}
        self.next_id:int=0
        self._add_special_token()

    def _add_special_token(self):
        special_tokens=['<PAD>','<UNK>','<BOS>','<EOS>']
        for token in special_tokens:
            if token not in self.token_to_id:
                self.token_to_id[token]=self.next_id
                self.id_to_token[self.next_id]=token
                self.next_id+=1
    def count_tokens(self,tokens:Iterable[str])->None:
        self.token_counts={}
        for token in tokens:
            if not isinstance(token,str):
                raise TypeError("Token must be str")
            self.token_counts[token]=(self.token_counts.get(token,0)+1)
    def assign_ids(self,min_freq:int=1)->None:
        sorted_tokens=sorted(self.token_counts.items(),key=lambda item:(-item[1],item[0]))
        for token,count in sorted_tokens:
            if count>=1 and token not in self.token_to_id:
                self.token_to_id[token]=self.next_id
                self.id_to_token[self.next_id]=token
                self.next_id+=1


    def built_vocab(self,tokens:Iterable[str],min_freq:int=1):
        self.count_tokens(tokens)
        self.assign_ids(min_freq=min_freq)

    def get_id(self,token:str)->int:
        return self.token_to_id.get(token,self.token_to_id['<UNK>'])

    def get_token(self,id:int)->str:
        return self.id_to_token.get(id,'<UNK>')
    
    def get_vocab_size(self)->int:
        return len(self.token_to_id)
    
    def contain(self,token:str)->bool:
        return token in self.token_to_id

    def save(self,path:str|Path)->None:
        data={
            "token_to_id":self.token_to_id,
            "token_counts":self.token_counts,
            "next_id":self.next_id
        }
        with open(path,'w',encoding='utf-8')as f:
            json.dump(data,f,ensure_ascii=False,indent=2)

    @classmethod
    def load_vocab(cls,path:str|Path)->"Vocabulary":
        with open(path,"r",encoding='utf-8')as f:
            data=json.load(f)

        vocab=cls()
        vocab.token_to_id=data['token_to_id']
        vocab.id_to_token={int(idx):token for token, idx in vocab.token_to_id.items()}
        vocab.token_counts=data.get("token_counts",{})
        vocab.next_id=data.get('next_id',len(vocab.token_to_id))
        return vocab

        

            
    
        
                

            

