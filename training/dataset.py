import torch 
from torch.utils.data import Dataset
from datasets import load_from_disk
class TranslationDataset(Dataset):
    def __init__(self,dataset):
        super().__init__()
        self.dataset=dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        input_ids=torch.tensor(self.dataset['input_ids'][index],dtype=torch.long)
        target_ids=torch.tensor(self.dataset['target_ids'][index],dtype=torch.long)
        assert input_ids.ndim==1 and target_ids.ndim==1,"input and target ids can be multu dim"
        return {"input_ids":input_ids,"target_ids":target_ids}

dataset=load_from_disk('data/encoded/train')
print("loaded_dataset")
TD=TranslationDataset(dataset=dataset)

