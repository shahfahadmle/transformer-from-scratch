from typing import cast

from datasets import load_from_disk
from tokenization.seq_builder import  encode_sent, eos_id, sos_id, tokenizer


def test_single_sentences():
  print("--- Testing Single Sentences ---")
  eng_text = "How are you tooo?"
  ur_text = "آپ کیسے ہیں؟"

  eng_ids = encode_sent(eng_text)
  ur_ids = encode_sent(ur_text)

  # Verify return types and SOS/EOS boundaries
  assert isinstance(eng_ids, list) and all(
      isinstance(x, int) for x in eng_ids
  )
  assert (
      eng_ids[0] == sos_id and eng_ids[-1] == eos_id
  ), "English SOS/EOS mismatch!"
  assert (
      eng_ids.count(sos_id) == 1 and eng_ids.count(eos_id) == 1
  ), "English must contain exactly one SOS and EOS!"
  assert (
      ur_ids[0] == sos_id and ur_ids[-1] == eos_id
  ), "Urdu SOS/EOS mismatch!"
  assert (
      ur_ids.count(sos_id) == 1 and ur_ids.count(eos_id) == 1
  ), "Urdu must contain exactly one SOS and EOS!"

  print("English IDs:", eng_ids)
  print("Decoded EN :", tokenizer.decode(eng_ids, skip_special_tokens=False))
  print("Urdu IDs   :", ur_ids)
  print("Decoded UR :", tokenizer.decode(ur_ids, skip_special_tokens=False)) 

if __name__=="__main__":
  test_single_sentences()









