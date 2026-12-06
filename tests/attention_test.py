from attention.multi_head_attention import MultiHeadAttention
import torch


torch.manual_seed(42)
batch_size = 2
seq_len = 4
d_model = 512
num_heads = 8

model = MultiHeadAttention(d_model, num_heads, dropout=0.0)
model.eval()


x = torch.randn(batch_size, seq_len, d_model)
mask = torch.tensor([
    [[[True, False, False, False]]],
    [[[True, True, True, False]]]
])

output, attention = model(query=x, key=x, value=x, mask=mask)
assert output.shape == (2, 4, 512)
assert attention.shape == (2, 8, 4, 4)

expanded_mask = mask.expand_as(attention)
assert torch.all(attention.masked_select(~expanded_mask) == 0)

rows_sum = attention.sum(dim=-1)
assert torch.allclose(rows_sum, torch.ones_like(rows_sum), atol=1e-6)
assert torch.isfinite(output).all()
assert torch.isfinite(attention).all()

print("All attention Masking Test Passed In case of MHA!")
print(f"Output shape :{output.shape}")
print(f"attention shape :{attention.shape}")
print(f"attention row sum :{rows_sum}")



query = torch.randn(2, 10, 512)
key = torch.randn(2, 20, 512)
value = torch.randn(2, 20, 512)

mask1 = torch.ones(2, 1, 1, 20, dtype=torch.bool)
mask1[0, :, :, 5:] = False
mask1[1, :, :, 15:] = False

output1, attention1 = model(query, key, value, mask=mask1)
assert output1.shape == (2, 10, 512)
assert attention1.shape == (2, 8, 10, 20)

expanded_mask1 = mask1.expand_as(attention1)
assert torch.all(attention1.masked_select(~expanded_mask1) == 0)

rows_sum1 = attention1.sum(dim=-1)
assert torch.allclose(rows_sum1, torch.ones_like(rows_sum1), atol=1e-6)
assert torch.isfinite(output1).all()
assert torch.isfinite(attention1).all()

print("All attention Masking Test Passed In case of Cross Attention!")
print(f"Output shape :{output1.shape}")
print(f"attention shape :{attention1.shape}")
print(f"attention row sum :{rows_sum1}")
