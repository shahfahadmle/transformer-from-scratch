import torch

from layers.layer_norm import LayerNorm

x = torch.randn(64, 100, 512)

model = LayerNorm(d_model=512)

out = model(x)

print("Input shape:", x.shape)
print("Output shape:", out.shape)

print("No NaN:", not torch.isnan(out).any().item())
print("No Inf:", not torch.isinf(out).any().item())

# Check learnable parameters
print("Parameters:", list(model.named_parameters()))

# Test gradients
loss = out.mean()
loss.backward()

print("Gamma gradient:", model.gamma.grad is not None)
print("Beta gradient:", model.beta.grad is not None)