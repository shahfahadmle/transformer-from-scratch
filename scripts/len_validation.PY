from datasets import load_from_disk

MAX_SOURCE_LEN=128
MAX_TARGET_LEN=128

dataset=load_from_disk('data/processed')

def filter_data(sample):
    eng_len=len(sample['en'].split())
    ur_len=len(sample['ur'].split()) 
    return eng_len<=MAX_SOURCE_LEN and ur_len<=MAX_TARGET_LEN

filterd_dataset=dataset.filter(filter_data)

filterd_dataset.save_to_disk('data/filter_data')
print(f"dataset saved to data/filter_data/")