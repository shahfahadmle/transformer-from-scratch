from functools import partial
from tokenization.seq_builder import pad_id
from torch.utils.data import DataLoader
from training.dataset import TranslationDataset
from training.padding import collate_batch

def create_dataloader(dataset,batch_size:int,shuffle:bool=True,pad_id:int=None,num_worker:int=0):
    translation_dataset=TranslationDataset(dataset)
    collate_fn=partial(collate_batch,pad_id=pad_id)

    dataloader=DataLoader(translation_dataset,
                          batch_size=batch_size,
                          collate_fn=collate_fn,
                          shuffle=shuffle,
                          num_workers=num_worker,
                          )
    return dataloader



