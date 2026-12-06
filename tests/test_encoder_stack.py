import torch
from encoder.encoder import EncoderStack
def create_model(num_layers=6):
    return EncoderStack(num_layers=num_layers,d_model=512,num_heads=8,d_ff=2048,dropout=0.0)

def test_number_of_layers():
    model = create_model(num_layers=6)
    assert len(model.layers) == 6

    print("Number of layers test passed!")


def test_output_shape():
    model = create_model()

    x = torch.randn(2, 10, 512)

    output, attention_weights = model(x,mask=None)

    assert output.shape == (2, 10, 512)
    assert len(attention_weights) == 6

    for weights in attention_weights:
        assert weights.shape == (2, 8, 10, 10)

    print("Output shape test passed!")


def test_padding_mask():
    model = create_model()

    x = torch.randn(2, 10, 512)

    # True = allowed, False = blocked
    mask = torch.ones(2, 1, 1, 10, dtype=torch.bool)

    mask[0, :, :, 8:] = False

    output, attention_weights = model(x, mask)

    assert output.shape == (2, 10, 512)

    for weights in attention_weights:
        assert torch.all(weights[0, :, :, 8:] == 0)

    print("Padding mask test passed!")


def test_parameter_independence():
    model = create_model()

    layer1 = model.layers[0]
    layer2 = model.layers[1]

    # Check attention parameters
    assert (
        layer1.attention.q_proj.weight
        is not layer2.attention.q_proj.weight
    )

    # Check FFN parameters
    assert (
        layer1.feedforward.fc1.weight
        is not layer2.feedforward.fc1.weight
    )

    print("Independent parameters test passed!")


def test_backward_propagation():
    model = create_model()

    x = torch.randn(2, 10, 512, requires_grad=True)

    output, attention_weights = model(x,mask=None)

    loss = output.mean()
    loss.backward()

    assert x.grad is not None

    for index, layer in enumerate(model.layers):

        assert layer.attention.q_proj.weight.grad is not None, (
            f"Layer {index}: Q projection gradient missing"
        )

        assert layer.attention.k_proj.weight.grad is not None, (
            f"Layer {index}: K projection gradient missing"
        )

        assert layer.attention.v_proj.weight.grad is not None, (
            f"Layer {index}: V projection gradient missing"
        )

        assert layer.feedforward.fc1.weight.grad is not None, (
            f"Layer {index}: FFN gradient missing"
        )

    print("Backward propagation test passed!")


def test_numerical_stability():
    model = create_model()

    x = torch.randn(2, 10, 512)

    output, attention_weights = model(x,mask=None)

    assert torch.isfinite(output).all()

    for weights in attention_weights:
        assert torch.isfinite(weights).all()

    print("Numerical stability test passed!")


def test_invalid_num_layers():
    try:
        create_model(num_layers=0)

    except ValueError:
        print("Invalid layer count test passed!")

    else:
        raise AssertionError(
            "Expected ValueError for num_layers=0"
        )


if __name__ == "__main__":

    test_number_of_layers()
    test_output_shape()
    test_padding_mask()
    test_parameter_independence()
    test_backward_propagation()
    test_numerical_stability()
    test_invalid_num_layers()

    print("\nAll EncoderStack tests passed!")