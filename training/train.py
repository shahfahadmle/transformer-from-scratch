import os
import torch
import time
from datasets import load_from_disk

from training.metrics import TrainingMetrics
from model.transformer import Transformer
from training.loss import TranslationLoss
from configs.config import get_device
from training.dataloader import create_dataloader
from training.trainer import Trainer
from training.checkpoint import save_checkpoint, load_checkpoint
from tokenization.seq_builder import pad_id
from training.shedular import get_transformer_scheduler


vocab_size = 20000
batch_size = 64
num_epochs = 100

metric_tracker = TrainingMetrics()

model = Transformer(
    src_vocab_size=vocab_size,
    tgt_vocab_size=vocab_size,
    d_model=512,
    num_heads=8,
    num_layers=6,
    d_ff=2048,
    max_len=128,
    dropout=0.1,
    eps=1e-5
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-4,
    betas=(0.9, 0.98),
    eps=1e-9
)

scheduler = get_transformer_scheduler(
    optimizer,
    d_model=512,
    warmup_steps=4000
)

loss_fn = TranslationLoss(pad_id=pad_id)

device = get_device()
print(f"Training device: {device}")

train_ds = load_from_disk(
    "data/encoded/train"
)

val_ds = load_from_disk(
    "data/encoded/validation"
)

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

trainer = Trainer(
    model=model,
    optimizer=optimizer,
    loss_fn=loss_fn,
    schedular=scheduler,
    device=device
)

checkpoint_dir = "checkpoints"
os.makedirs(checkpoint_dir, exist_ok=True)

checkpoint_path = os.path.join(
    checkpoint_dir,
    "latest.pt"
)
best_path = os.path.join(
    checkpoint_dir,
    "best.pt"
)

start_epoch = 0

if os.path.exists(checkpoint_path):

    start_epoch, previous_train_loss, previous_val_loss = load_checkpoint(
        path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device
    )

    print("Checkpoint found.")
    print(f"Resuming after epoch: {start_epoch}")
    print(f"Previous training loss: {previous_train_loss:.4f}")
    print(f"Previous validation loss: {previous_val_loss:.4f}")

else:
    print("No checkpoint found. Starting from scratch.")

for epoch in range(start_epoch, num_epochs):

    epoch_start_time = time.time()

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

    # Metrics
    epoch_duration = time.time() - epoch_start_time
    learning_rate = optimizer.param_groups[0]["lr"]

    is_best = metric_tracker.record_epoch(
        epoch=epoch + 1,
        training_loss=training_loss,
        validation_loss=validation_loss,
        learning_rate=learning_rate,
        epoch_duration=epoch_duration
    )
    if is_best:
        save_checkpoint(model=model,optimizer=optimizer,
                        scheduler=scheduler,current_epoch=epoch+1,
                        training_loss=training_loss,validation_loss=validation_loss,
                        dest_path=best_path)
        print("best model checkpoint is saved .")

    print(f"\nEpoch {epoch + 1}/{num_epochs}")
    print(f"Training Loss: {training_loss:.4f}")
    print(f"Validation Loss: {validation_loss:.4f}")
    print(f"Learning Rate: {learning_rate:.8f}")
    print(f"Epoch Duration: {epoch_duration:.2f} seconds")
    print(f"Best Validation Loss: {metric_tracker.best_validation_loss:.4f}")

    # Save latest checkpoint
    save_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        current_epoch=epoch + 1,
        training_loss=training_loss,
        validation_loss=validation_loss,
        dest_path=checkpoint_path
    )

    print(f"Checkpoint saved: {checkpoint_path}")

if start_epoch >= num_epochs:
    print(
        f"Training already completed: "
        f"{start_epoch}/{num_epochs} epochs."
    )