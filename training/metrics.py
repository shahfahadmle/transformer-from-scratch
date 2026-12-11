import torch

class TrainingMetrics:
    def __init__(self):
        self.best_val_loss=float('-inf')
        self.training_history=[]
    def record_epoch(self,epoch,training_loss,validation_loss,
                     learning_rate,epoch_duration):
        metrics={
            'epoch':epoch,
            'training_loss':training_loss,
            'validation_loss':validation_loss,
            'learning_rate':learning_rate,
            'epoch_duration':epoch_duration

        }
        self.training_history.append(metrics)
        is_best=validation_loss<self.best_val_loss
        if is_best:
            self.best_val_loss=validation_loss
        return is_best