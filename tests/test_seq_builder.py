from tokenization.seq_builder import (
    encode_sent,
    tokenizer,
    sos_id,
    eos_id,
    MAX_LEN
)

from training.padding import (
    pad_sequences,
    collate_batch
)
pad_id=tokenizer.token_to_id("<PAD>")
# Test English
english_ids = encode_sent("How are you?")

assert english_ids[0] == sos_id
assert english_ids[-1] == eos_id
assert english_ids.count(sos_id) == 1
assert english_ids.count(eos_id) == 1
assert pad_id not in english_ids

# Test Urdu
urdu_ids = encode_sent("آپ کیسے ہیں؟")

assert urdu_ids[0] == sos_id
assert urdu_ids[-1] == eos_id
assert urdu_ids.count(sos_id) == 1
assert urdu_ids.count(eos_id) == 1
assert pad_id not in urdu_ids

# Test empty text
empty_ids = encode_sent("")

assert empty_ids == [sos_id, eos_id]

# Test long sentence
long_text = " ".join(["hello"] * 300)
long_ids = encode_sent(long_text)

assert len(long_ids) == MAX_LEN
assert long_ids[0] == sos_id
assert long_ids[-1] == eos_id

# Test dynamic padding
sequences = [
    [2, 10, 3],
    [2, 11, 12, 13, 3],
    [2, 14, 3]
]

padded = pad_sequences(sequences, pad_id)

assert all(len(seq) == 5 for seq in padded)
assert padded[0][-2:] == [pad_id, pad_id]
assert padded[2][-2:] == [pad_id, pad_id]

# Test source and target independently
batch = [
    {
        "input_ids": [2, 10, 3],
        "target_ids": [2, 20, 21, 3]
    },
    {
        "input_ids": [2, 11, 12, 3],
        "target_ids": [2, 22, 3]
    }
]

result = collate_batch(batch, pad_id)

assert all(len(x) == 4 for x in result["input_ids"])
assert all(len(x) == 4 for x in result["target_ids"])

print("All sequence and padding tests passed!")