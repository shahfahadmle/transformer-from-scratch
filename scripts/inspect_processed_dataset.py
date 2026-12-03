from datasets import load_from_disk


dataset=load_from_disk("data/processed")
print("Loaded splits:", list(dataset.keys()))
print("Dataset Structure ",dataset)

# print("\n--- First 3 Train Examples ---")
# for i in range(3):
#     print(f"Row {i}: {dataset['train'][i]}")


# for split in dataset.keys():
#     empty_en = sum(1 for row in dataset[split] if not row['en'].strip())
#     empty_ur = sum(1 for row in dataset[split] if not row['ur'].strip())
#     print(f"\n[{split}] Empty English rows: {empty_en} | Empty Urdu rows: {empty_ur}")
#     if empty_en and empty_ur:
#         print(f"En :{empty_en}  | UR :{empty_ur}")

for split in dataset.keys():
    empty_indices=[i for i,row in enumerate(dataset[split])
                  if not row['en'].strip() or row['ur'].strip()]
for idx in empty_indices[:]:
        print(f"  Row {idx}:")
        print(f"  PROC: {dataset[split][idx]}")