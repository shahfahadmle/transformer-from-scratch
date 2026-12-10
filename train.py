import os
import torch

from datasets import load_from_disk

from model.transformer import Transformer
from training.loss import TranslationLoss
from configs.config import get_device
from training.dataloader import create_dataloader
from training.trainer import Trainer
from training.checkpoint import save_checkpoint, load_checkpoint
from tokenization.seq_builder import pad_id
from training.shedular import get_transformer_scheduler


def main():

    
    vocab_size = 20000  
    batch_size = 8
    num_epochs = 4

    # 2. Initialize model
    model = Transformer(
        src_vocab_size=vocab_size,
        tgt_vocab_size=vocab_size,
        d_model=128,
        num_heads=4,
        num_layers=2,
        d_ff=512,
        max_len=128,
        dropout=0.1,
        eps=1e-5
    )

    # 3. Optimizer and loss
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-4,
        beta=(0.9,0.98),
        eps=1e-9
    )
    schedular=get_transformer_scheduler(optimizer,d_model=128,warmup_steps=4000)

    loss_fn = TranslationLoss(pad_id=pad_id)

    # 4. Device
    device = get_device()
    print(f"Training device: {device}")

    # 5. Load datasets
    train_ds = load_from_disk(
        "data/encoded/train"
    ).select(range(200))

    val_ds = load_from_disk(
        "data/encoded/validation"
    ).select(range(200))

    train_dataloader = create_dataloader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        pad_id=pad_id,
        num_worker=0
    )

    validation_dataloader = create_dataloader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        pad_id=pad_id,
        num_worker=0
    )

    # 6. Initialize trainer
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        schedular=schedular,
        device=device
    )

    # 7. Create checkpoint directory
    checkpoint_dir = "checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)

    checkpoint_path = os.path.join(
        checkpoint_dir,
        "latest.pt"
    )

    # 8. Restore checkpoint if available
    start_epoch = 0

    if os.path.exists(checkpoint_path):

        start_epoch, previous_train_loss, previous_val_loss = load_checkpoint(
            path=checkpoint_path,
            model=model,
            optimizer=optimizer,
            scheduler=schedular,
            device=device
        )

        print("Checkpoint found.")
        print(f"Resuming after epoch: {start_epoch}")
        print(f"Previous training loss: {previous_train_loss:.4f}")
        print(f"Previous validation loss: {previous_val_loss:.4f}")

    else:
        print("No checkpoint found. Starting from scratch.")

    # 9. Training loop
    for epoch in range(start_epoch, num_epochs):

        total_loss = 0.0
        total_valid_tokens = 0

        # Training
        for batch in train_dataloader:

            loss = trainer.train_step(batch)

            valid_tokens = (
                batch["target_ids"][:, 1:] != pad_id
            ).sum().item()

            total_loss += loss * valid_tokens
            total_valid_tokens += valid_tokens

        if total_valid_tokens == 0:
            raise ValueError("No valid training tokens found.")

        training_loss = total_loss / total_valid_tokens

        # Validation
        validation_loss = trainer.validate(
            validation_dataloader
        )

        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        print(f"Training Loss: {training_loss:.4f}")
        print(f"Validation Loss: {validation_loss:.4f}")

        # Save checkpoint
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=schedular,
            current_epoch=epoch + 1,
            training_loss=training_loss,
            validation_loss=validation_loss,
            dest_path=checkpoint_path
        )

        print(f"Checkpoint saved: {checkpoint_path}")

    if start_epoch >= num_epochs:
        print(f"Training already completed: {start_epoch}/{num_epochs} epochs.")


if __name__ == "__main__":
    main()