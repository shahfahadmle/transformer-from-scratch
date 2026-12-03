from tokenization.vocabulary import Vocabulary
from pathlib import Path
tokens = ['i', 'love', 'machine', 'learning', 'i', 'love', 'here', 'is', 'i', 'love', 'dl', 'machine', 'ml']

vocab = Vocabulary()
vocab.built_vocab(tokens)

print("Token to ID:", vocab.token_to_id)
print("ID to Token:", vocab.id_to_token)
print("Token counts:", vocab.token_counts)
print(f"ID for love :{vocab.get_id('love')}")
print(f"ID for Unknown words is : {vocab.get_id('ammazing')}")
print(f"token for  id = 5 is : {vocab.get_token(5)}")
print(f"token for unknown id is : {vocab.get_token(900)}")
print(f"Khan in vocab :{vocab.contain('Khan')}")
print(f"machine in vocab : {vocab.contain('machine')}")
path=Path("tests/vocabulary.json")
vocab.save(path=path)
new_vocab=vocab.load_vocab('vocabular.json')
print("new vocab laoded")



