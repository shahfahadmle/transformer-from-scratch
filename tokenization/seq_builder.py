from tokenizers import Tokenizer

MAX_LEN=128
tokenizer=Tokenizer.from_file('tokenization/bpe_en_ur.json')

eos_id=tokenizer.token_to_id('<EOS>')
sos_id=tokenizer.token_to_id('<SOS>')




assert sos_id is not None and eos_id is not None,"EOS and SOS canot be None"

def encode_sent(sample:str)->list:

    token_ids=tokenizer.encode(sample,add_special_tokens=False).ids
    token_ids=[token_id for token_id in token_ids if token_id not in (sos_id,eos_id)]

    token_ids=token_ids[:MAX_LEN-2]

    ids =[sos_id]+token_ids+[eos_id]

    return ids

def apply_dataset(sample:str)->dict:
    eng_sent=sample['en']
    ur_sent=sample['ur']

    return {
        'input_ids':encode_sent(eng_sent),
        'target_ids':encode_sent(ur_sent)

    }


    