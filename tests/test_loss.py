import torch
import torch.nn.functional as F
from training.loss import TranslationLoss 

def test_translation_loss():
    pad_id = 0
    B, T, V = 2, 3, 5
    criterion = TranslationLoss(pad_id=pad_id)

    
    logits = torch.randn(B, T, V, requires_grad=True)
    targets = torch.tensor([[3, 4, 2],  
        [3, 4, 2]   
    ])
    loss = criterion(logits, targets)
    
    assert loss.ndim == 0, "Loss must be a scalar tensor"
    assert not torch.isnan(loss), "Loss should not be NaN"
    

    loss.backward()
    assert logits.grad is not None, "Gradients did not flow back to logits"

   
    logits_modified = logits.detach().clone()
    logits_modified[0, 2, :] += 100.0 
    
    loss_modified = criterion(logits_modified, targets)
    assert torch.isclose(loss, loss_modified), "Padded tokens should not affect the loss!"

  
    simple_logits = torch.tensor([[[0.0, 10.0, 0.0]]])  # Shape: (1, 1, 3)
    simple_target = torch.tensor([[1]])                 # Shape: (1, 1)
    
    expected_loss = F.cross_entropy(simple_logits.view(-1, 3), simple_target.view(-1))
    actual_loss = criterion(simple_logits, simple_target)
    assert torch.isclose(actual_loss, expected_loss), f"Expected {expected_loss}, got {actual_loss}"

    print("All TranslationLoss tests passed!")

if __name__ == "__main__":
    test_translation_loss()
