import torch

class TrainingMetrics:
    def __init__(self,best_val_loss,training_history):
        self.best_val_loss=best_val_loss
        self.training_history=training_history
    def record_epoch(self,training_loss,validation_loss,learning_rate,epoch_duration):
        hist={
            'training_loss':training_loss,
            'validation_loss':validation_loss,
            'learning_rate':learning_rate,
            'epoch_duration':epoch_duration

        }
        self.training_history.append(hist)