from datasets import load_from_disk,DatasetDict
#find same sents accross differnet datasets-components
dataset=load_from_disk('data/raw')
print(f"Loadded dataset compnents ; {dataset.keys()}")

# split_pairs={}

# for split_name,ds in dataset.items():
#     pairs=set()
#     sample=ds[0]['translation']
#     lang1,lang2=list(sample.keys())

    

#     for item in ds['translation']:
#         pair=(item[lang1],item[lang2])
#         pairs.add(pair)

#     split_pairs[split_name]=pairs
#     print(f"{split_name} :{len(pairs)} unique pairs.")

# splits=list(split_pairs.keys())
# for i in range(len(splits)):
#     for j in range(i+1,len(splits)):
#         s1,s2=splits[i],splits[j]
#         overlap=split_pairs[s1] &split_pairs[s2]
#         print(f"Overlap Between {s1} and {s2} :{len(overlap)} pairs")
#         if overlap:
#             print(f"Duplicate samples :{list(overlap)[:3]}")

#         print(f"\n--- Overlapping sentences between {s1} and {s2} ---")
#         for sent1, sent2 in overlap:
#             print(f"• {lang1}: {sent1}")
#             print(f"  {lang2}: {sent2}\n")


sent_sets={'train':set(),
            'validation':set(),
            'test':set()
}
for split_name,ds in dataset.items():
    if split_name in sent_sets:
        lang1=list(ds[0]['translation'].keys())[0]
        sent_sets[split_name].update([item[lang1] for item in ds['translation']])

train_eng_sent = sent_sets["train"]
val_eng_sent = sent_sets["validation"]
test_eng_sent = sent_sets["test"]

print("Total Overlapping in train and validation :",len(train_eng_sent & val_eng_sent))
print("Total overlaping in train tesing : ",len(train_eng_sent & test_eng_sent))
print("Total overlapping in validation and testing : ",len(val_eng_sent & test_eng_sent))
