import numpy as np
from datasets import load_from_disk



dataset=load_from_disk('data/filter_data')
print("loaded dataset")
eng_collection={'train':[],
                'validation':[],
                'test':[]
                }
ur_collection={
    'train':[],
    'validation':[],
    'test':[]
}
for split_name,ds in dataset.items():
    for row in dataset[split_name]['en']:
        total=0
        for word in row.split():
            total+=1
        eng_collection[split_name].append(total)

    for row in dataset[split_name]['ur']:
        total=0
        for word in row.split():
            total+=1
        ur_collection[split_name].append(total)
print('='*10,"English","="*10)
for split_name,val in eng_collection.items():

    print('='*10,split_name,"="*10)
    print(f"Min :{np.min(val)}")
    print(f"Max :{np.max(val)}")
    print(f"mean :{np.mean(val)}")
    print(f"Median:{np.median(val)}")
    p90,p95,p99=np.percentile(val,[90,95,99])
    print(f"90 percentile :{p90}")
    print(f"95 percentile :{p95}")
    print(f"99 percentile :{p99}")

print('='*10,"URDU","="*10)
for split_name,val in ur_collection.items():

    print('='*10,split_name,"="*10)
    print(f"Min :{np.min(val)}")
    print(f"Max :{np.max(val)}")
    print(f"mean :{np.mean(val)}")
    print(f"Median:{np.median(val)}")
    p90,p95,p99=np.percentile(val,[90,95,99])
    print(f"90 percentile :{p90}")
    print(f"95 percentile :{p95}")
    print(f"99 percentile :{p99}")

en_indixes={'train':[],
         'validation':[],
         'test':[]
         }
ur_indixes={'train':[],
         'validation':[],
         'test':[]
         }
# for split_name,ds in dataset.items():
for idx,row in enumerate(dataset[split_name]['en']):
    if len(row)==0:
        en_indixes[split_name]=idx
print("In english sentences minimum indices.")
for name,idxs in en_indixes.items():
    print(repr(f"Section : {name } \n {idxs}"))


print("In Urdu sentences minimum indices.")
for split_name,ds in dataset.items():
    for idx,row in enumerate(dataset[split_name]['ur']):
        if len(row)==0:
            ur_indixes[split_name]=idx

for name,idxs in ur_indixes.items():
    print(repr(f"Section : {name } \n {idxs}"))

en_long_idx={'train':[],
         'validation':[],
         'test':[]
         }
ur_long_idx={'train':[],
         'validation':[],
         'test':[]
         }
for split_name,ds in dataset.items():
    for idx,row in enumerate(dataset[split_name]['en']):
        if len(row)>p99:
            en_long_idx[split_name]=idx

print("In english sentences maximun than 99 percentile indices.")
for name,idxs in en_long_idx.items():
    print(f"Section : {name } \n {idxs}")



for split_name,ds in dataset.items():
    for idx,row in enumerate(dataset[split_name]['ur']):
        if len(row)==p99:
            ur_long_idx[split_name]=idx

print("In Urdu sentences maximun than 99 percentile indices.")
for name,idxs in ur_long_idx.items():
    print(f"Section : {name } \n {idxs}")