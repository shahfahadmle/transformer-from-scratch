import torch
from datasets import load_from_disk

from model.transformer import Transformer
from training.loss import TranslationLoss
from configs.config import get_device
from training.dataloader import create_dataloader
from tokenization.seq_builder import pad_id
from training.trainer import Trainer


def run_pipeline_test():
    device = get_device()
    print(f"Using device: {device}")

    model = Transformer(
        src_vocab_size=20000,
        tgt_vocab_size=20000,
        d_model=120,
        num_heads=2,
        num_layers=6,
        d_ff=512,
        max_len=128,
        dropout=0.1,
        eps=1e-5,
    )
    opt = torch.optim.Adam(model.parameters(), lr=0.0001)
    loss_fn = TranslationLoss(pad_id=pad_id)

    train_dataset = load_from_disk("data/encoded/train").select(range(100))
    val_dataset = load_from_disk("data/encoded/validation").select(range(100))

    train_dataloader = create_dataloader(
        train_dataset,
        batch_size=64,
        shuffle=True,
        pad_id=pad_id,
        num_worker=0,
    )
    val_dataloader = create_dataloader(
        val_dataset,
        batch_size=64,
        shuffle=False,
        pad_id=pad_id,
        num_worker=0,
    )

    trainer = Trainer(model=model, optimizer=opt, loss_fn=loss_fn, device=device)

    # Snapshot initial weights to verify model actually updates
    initial_weights = [p.clone().detach() for p in model.parameters() if p.requires_grad]

    num_epochs = 2
    train_losses = []

    for epoch in range(num_epochs):
        total_loss = 0.0
        total_valid_tokens = 0

        for batch in train_dataloader:
            loss = trainer.train_step(batch)
            valid_tokens = (batch["target_ids"][:, 1:] != pad_id).sum().item()
            total_loss += loss * valid_tokens
            total_valid_tokens += valid_tokens

        if total_valid_tokens == 0:
            raise ValueError("No valid target token found in training set.")

        average_train_loss = total_loss / total_valid_tokens
        val_loss = trainer.validate(val_dataloader)

        assert not torch.isnan(torch.tensor(average_train_loss)), "Train loss is NaN!"
        assert not torch.isnan(torch.tensor(val_loss)), "Val loss is NaN!"

        train_losses.append(average_train_loss)
        print(
            f"Epoch: {epoch + 1}/{num_epochs} | "
            f"Training Loss: {average_train_loss:.4f} | "
            f"Validation Loss: {val_loss:.4f}"
        )

    # Check weights changed
    weights_changed = any(
        not torch.equal(w0, w1)
        for w0, w1 in zip(initial_weights, [p for p in model.parameters() if p.requires_grad])
    )
    assert weights_changed, "Pipeline failed: model weights did not update!"
    assert train_losses[-1] < train_losses[0], "Warning: training loss did not decrease!"

    print("\nPipeline test PASSED successfully!")


if __name__ == "__main__":
    run_pipeline_test()
# from model.transformer import Transformer
# from training.loss import TranslationLoss
# from configs.config import get_device
# import torch
# import torch.nn.functional as F
# from training.dataset import TranslationDataset
# from training.dataloader import create_dataloader
# from tokenization.seq_builder import pad_id
# from datasets import load_from_disk
# from training.trainer import Trainer


# model=Transformer(src_vocab_size=20000,tgt_vocab_size=20000,d_model=120,
#                 num_heads=2,num_layers=6,d_ff=512,max_len=128,dropout=0.1,eps=1e-5)
# opt=torch.optim.Adam(model.parameters(),lr=0.0001)
# loss_fn=TranslationLoss(pad_id=pad_id)
# device=get_device()
# train_dataset=load_from_disk('data/encoded/train').select(range(100))

# dataloader=create_dataloader(train_dataset,64,shuffle=True,pad_id=pad_id,num_worker=0)
# trainer=Trainer(model=model,optimizer=opt,loss_fn=loss_fn,device=device)
# num_epochs=2
# for epoch in range(num_epochs):
#     total_loss=0.0
#     total_valid_tokens=0
#     for batch in dataloader:
#         loss=trainer.train_step(batch)
#         valid_tokens=(batch['target_ids'][:,1:]!=pad_id).sum().item()
#         total_loss+=loss*valid_tokens
#         total_valid_tokens+=valid_tokens
#     if total_valid_tokens==0:
#         raise ValueError("No valid target Token found.")
#     average_loss=total_loss/total_valid_tokens
#     print(f"Epoch :{epoch+1}/{num_epochs} | "f"Training Loss : {average_loss:.4f}")



# trainer.validate(batch_size=64)


