from training.sequence_shift import shift_target_sequence
from tokenization.seq_builder import pad_id
import torch

class Trainer:
    def __init__(self, model, optimizer, loss_fn, device):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device

    def _forward_batch(self, batch):
        input_ids = batch["input_ids"].to(self.device)
        target_ids = batch["target_ids"].to(self.device)
        encoder_mask = batch["encoder_mask"].to(self.device)
        decoder_mask = batch["decoder_mask"].to(self.device)

        decoder_input, label = shift_target_sequence(target_ids=target_ids)
        target_len = decoder_input.size(1)
        decoder_mask = decoder_mask[:, :, :target_len, :target_len]

        logits = self.model(
            src_ids=input_ids,
            tgt_ids=decoder_input,
            src_mask=encoder_mask,
            tgt_mask=decoder_mask,
        )
        loss = self.loss_fn(logits, label)
        return loss, label

    def train_step(self, batch):
        self.model.train()
        self.optimizer.zero_grad()

        loss, _ = self._forward_batch(batch)
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def validate(self, val_dataloader):
        self.model.eval()
        total_loss = 0.0
        total_valid_tokens = 0

        with torch.no_grad():
            for batch in val_dataloader:
                loss, label = self._forward_batch(batch)
                valid_tokens = (label != pad_id).sum().item()
                total_loss += loss.item() * valid_tokens
                total_valid_tokens += valid_tokens

        if total_valid_tokens == 0:
            raise ValueError("No valid target token found in validation set.")

        return total_loss / total_valid_tokens