from training.sequence_shift import shift_target_sequence
from tokenization.seq_builder import pad_id
import torch

class Trainer:
    def __init__(self, model, optimizer, loss_fn,schedular, device,max_grad_norm=1.0):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device
        self.schedular=schedular
        self.max_grad_norm=max_grad_norm
        if max_grad_norm<=0:
            raise ValueError("Max grad norm must not be negative")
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
        self.optimizer.zero_grad(set_to_none=True)

        loss, _ = self._forward_batch(batch)
        torch.nn.utils.clip_grad_norm_(model.parameters(),max_norm=self.max_grad_norm)
        loss.backward()
        self.optimizer.step()
        self.schedular.step()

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