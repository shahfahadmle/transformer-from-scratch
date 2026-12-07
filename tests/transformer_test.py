import torch
import torch.nn as nn

from model.transformer import Transformer


def create_model():

    model = Transformer(
        src_vocab_size=1000,
        tgt_vocab_size=1500,
        d_model=64,
        num_heads=4,
        num_layers=2,
        d_ff=128,
        max_len=128,
        dropout=0.1
    )

    return model


def test_forward_pass():

    model = create_model()

    src_ids = torch.randint(0, 1000, (2, 10))
    tgt_ids = torch.randint(0, 1500, (2, 8))

    model.eval()

    with torch.no_grad():
        logits = model(src_ids, tgt_ids)

    assert logits.shape == (2, 8, 1500)

    print("Forward pass test passed!")


def test_different_batch_sizes():
    model = create_model()
    model.eval()

    src_ids = torch.randint(0, 1000, (4, 10))
    tgt_ids = torch.randint(0, 1500, (4, 8))

    with torch.no_grad():
        logits = model(src_ids, tgt_ids)
    assert logits.shape == (4, 8, 1500)
    print("Different batch sizes test passed!")


def test_different_vocabulary_sizes():
    model = create_model()
    assert model.output_proj.linear_projection.out_features == 1500
    print("Target vocabulary size test passed!")


def test_backward_propagation():
    model = create_model()
    src_ids = torch.randint(0, 1000, (2, 10))
    tgt_ids = torch.randint(0, 1500, (2, 8))
    model.train()

    logits = model(src_ids, tgt_ids)

    loss = logits.mean()

    loss.backward()

    for name, parameter in model.named_parameters():

        if parameter.requires_grad:

            assert parameter.grad is not None, (
                f"Gradient missing for {name}"
            )

            assert torch.isfinite(parameter.grad).all(), (
                f"Invalid gradient for {name}"
            )

    print("Backward propagation test passed!")


def test_numerical_stability():

    model = create_model()

    src_ids = torch.randint(0, 1000, (2, 10))
    tgt_ids = torch.randint(0, 1500, (2, 8))

    model.eval()

    with torch.no_grad():
        logits = model(src_ids, tgt_ids)

    assert torch.isfinite(logits).all()

    print("Numerical stability test passed!")


def test_invalid_source_token():

    model = create_model()

    src_ids = torch.tensor([[1000, 5, 10]])
    tgt_ids = torch.randint(0, 1500, (1, 5))

    try:
        model(src_ids, tgt_ids)
        assert False, "Invalid source token was accepted!"

    except (IndexError, RuntimeError):
        print("Invalid source token test passed!")


def test_invalid_target_token():

    model = create_model()

    src_ids = torch.randint(0, 1000, (1, 5))
    tgt_ids = torch.tensor([[1500, 10, 20]])

    try:
        model(src_ids, tgt_ids)
        assert False, "Invalid target token was accepted!"

    except (IndexError, RuntimeError):
        print("Invalid target token test passed!")


def test_invalid_input_dimensions():

    model = create_model()

    src_ids = torch.randint(0, 1000, (2, 10, 5))
    tgt_ids = torch.randint(0, 1500, (2, 8))

    try:
        model(src_ids, tgt_ids)
        assert False, "Invalid input dimensions were accepted!"

    except (ValueError, RuntimeError):
        print("Invalid input dimensions test passed!")


if __name__ == "__main__":

    test_forward_pass()
    test_different_batch_sizes()
    test_different_vocabulary_sizes()
    test_backward_propagation()
    test_numerical_stability()
    test_invalid_source_token()
    test_invalid_target_token()
    test_invalid_input_dimensions()

    print("\nAll Transformer tests passed!")