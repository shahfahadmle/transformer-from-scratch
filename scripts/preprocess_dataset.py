from datasets import load_from_disk
from tokenization.preprocess import TextProcessor



SAVE_PATH='data/processed'

eng_proc=TextProcessor(lang='en',normalization=True,lower_case=True,
                       norm_ws=True,punc=True,remove_html=True,remove_url=True)

ur_proc=TextProcessor(lang='ur',normalization=True,
                       norm_ws=True,punc=True,remove_html=True,remove_url=True)

def clean_dataset(example):
    eng_clean=eng_proc.process(example['translation']['en'])
    ur_clean=ur_proc.process(example['translation']['ur'])

    return {'en':eng_clean,'ur':ur_clean}
if __name__=='__main__':
    dataset=load_from_disk('data/raw')
    print(f"Loadded dataset compnents ; {dataset.keys()}")
    print("Sample row:", dataset['train'][0])  
    processed_dataset=dataset.map(clean_dataset,
                                remove_columns=['translation'],
                                num_proc=3)
    processed_dataset.save_to_disk(SAVE_PATH)
    print(f"Saved processed dataset to {SAVE_PATH}")
