import torch
from encoder.encoder_layer import Encoder

def test_encoder_output_shape():
    model = Encoder(d_model=512,num_heads=8,d_ff=2048,dropout=0.1)

    x = torch.randn(2, 10, 512)
    output, attention_weights = model(x)

    assert output.shape == (2, 10, 512)
    assert attention_weights.shape == (2, 8, 10, 10)

    print("Output shape test passed!")


def test_encoder_with_padding_mask():
    model = Encoder(d_model=512,num_heads=8,d_ff=2048,dropout=0.0)

    x = torch.randn(2, 10, 512)
    mask = torch.ones(2, 1, 1, 10, dtype=torch.bool)
    mask[0, :, :, 8:] = False

    output, attention_weights = model(x, mask)

    assert output.shape == (2, 10, 512)

    assert torch.all(attention_weights[0, :, :, 8:] == 0)

    assert torch.all(attention_weights[1] > 0)

    print("Encoder padding mask test passed!")


def test_encoder_no_nan_or_inf():
    model = Encoder(d_model=512,num_heads=8,d_ff=2048,dropout=0.0)

    x = torch.randn(2, 10, 512)
    output, attention_weights = model(x)

    assert torch.isfinite(output).all()
    assert torch.isfinite(attention_weights).all()

    print("Numerical stability test passed!")


def test_encoder_backward():
    model = Encoder(d_model=512,num_heads=8,d_ff=2048,dropout=0.0)

    x = torch.randn(2, 10, 512, requires_grad=True)
    output, attention_weights = model(x)

    loss = output.mean()
    loss.backward()

    assert x.grad is not None

    assert model.attention.q_proj.weight.grad is not None
    assert model.attention.k_proj.weight.grad is not None
    assert model.attention.v_proj.weight.grad is not None
    assert model.attention.out.weight.grad is not None

    assert model.feedforward.fc1.weight.grad is not None
    assert model.feedforward.fc2.weight.grad is not None

    print("Encoder backward propagation test passed!")


def test_independent_layer_norm():
    model = Encoder(d_model=512,num_heads=8,d_ff=2048)

    norm1_gamma = model.addnorm1.layernorm.gamma
    norm2_gamma = model.addnorm2.layernorm.gamma

    assert norm1_gamma is not norm2_gamma
    assert norm1_gamma.shape == (512,)
    assert norm2_gamma.shape == (512,)

    print("Independent LayerNorm test passed!")


def test_encoder_batch_size_one():
    model = Encoder(d_model=512,num_heads=8,d_ff=2048,dropout=0.0)

    x = torch.randn(1, 5, 512)
    output, attention_weights = model(x)

    assert output.shape == (1, 5, 512)
    assert attention_weights.shape == (1, 8, 5, 5)

    print("Batch size one test passed!")


if __name__ == "__main__":

    test_encoder_output_shape()
    test_encoder_with_padding_mask()
    test_encoder_no_nan_or_inf()
    test_encoder_backward()
    test_independent_layer_norm()
    test_encoder_batch_size_one()

    print("\nAll Encoder tests passed!")