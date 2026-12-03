from datasets import load_from_disk, Dataset
import sys
sys.stdout.reconfigure(encoding="utf-8")



dataset=load_from_disk('data/raw')
print("Loaded splits:", list(dataset.keys()))
train_pair=set()
for split_name,ds in dataset.items():
    samples=ds[0]['translation']
    seen=set()
    exact_dup=0
    src_only_seen=set()
    src_dup=0
    lang1,lang2=list(samples.keys())

    missing_rows=ds.filter(
        lambda x:
        (
            not x['translation'].get(lang1)
            or not x['translation'].get(lang1).strip()
            or not x['translation'].get(lang2)
            or not x['translation'].get(lang2).strip()
        )
    )
    for item in ds['translation']:
        s1=item[lang1].strip()
        s2=item[lang2].strip()
        pair=(s1,s2)

        if pair in seen:
            exact_dup+=1
        else:
            seen.add(pair)

        if s1 in src_only_seen:
            src_dup+=1
        else:
            src_only_seen.add(s1)
    if split_name=='train':
        train_pair=seen
    if split_name != "train" and train_pair:
        leakage = len(seen & train_pair)
        print(f"Leaked into Train Split: {leakage}")


    
    print(f"\n--- {split_name.upper()} ---")
    print(f"Total Rows: {len(ds)}")
    print(f"Total Missing Values: {len(missing_rows)}")
    print(f"Sample: {ds['translation'][1]}")
    print(f"\n--- {split_name.upper()} ---")
    print(f"Total Rows: {len(ds)}")
    print(f"Exact Duplicate Pairs: {exact_dup}")
    print(f"Duplicate Source Sentences: {src_dup}")
