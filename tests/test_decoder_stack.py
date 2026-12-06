import pytest
import torch
import torch.nn as nn

from decoder.decoder_stack import DecoderStack

BATCH_SIZE = 2
TARGET_LEN = 15
SOURCE_LEN = 20

D_MODEL = 512
NUM_HEADS = 8
D_FF = 2048
NUM_LAYERS = 6
DROPOUT = 0.0


def create_decoder_stack(num_layers=NUM_LAYERS):
    return DecoderStack(
        num_layers=num_layers,
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        d_ff=D_FF,
        dropout=DROPOUT
    )


def create_target_mask(batch_size, target_len):
    # True = allowed, False = blocked

    causal_mask = torch.tril(
        torch.ones(target_len, target_len, dtype=torch.bool)
    )

    padding_mask = torch.ones(
        batch_size, 1, 1, target_len,
        dtype=torch.bool
    )

    return padding_mask & causal_mask.unsqueeze(0).unsqueeze(0)


def create_source_mask(batch_size, source_len):
    return torch.ones(
        batch_size, 1, 1, source_len,
        dtype=torch.bool
    )


def test_number_of_layers():

    decoder = create_decoder_stack()

    assert len(decoder.layers) == NUM_LAYERS

    print("Number of decoder layers test passed!")

def test_output_shapes():

    decoder = create_decoder_stack()

    x = torch.randn(BATCH_SIZE, TARGET_LEN, D_MODEL)

    encoder_output = torch.randn(
        BATCH_SIZE, SOURCE_LEN, D_MODEL
    )

    target_mask = create_target_mask(
        BATCH_SIZE, TARGET_LEN
    )

    source_mask = create_source_mask(
        BATCH_SIZE, SOURCE_LEN
    )

    output, all_self_weights, all_cross_weights = decoder(
        x,
        encoder_output,
        target_mask,
        source_mask
    )

    assert output.shape == (
        BATCH_SIZE, TARGET_LEN, D_MODEL
    )

    assert len(all_self_weights) == NUM_LAYERS
    assert len(all_cross_weights) == NUM_LAYERS

    for weights in all_self_weights:
        assert weights.shape == (
            BATCH_SIZE, NUM_HEADS, TARGET_LEN, TARGET_LEN
        )

    for weights in all_cross_weights:
        assert weights.shape == (
            BATCH_SIZE, NUM_HEADS, TARGET_LEN, SOURCE_LEN
        )

    print("Output shapes test passed!")

def test_causal_masking():

    decoder = create_decoder_stack()
    decoder.eval()

    x = torch.randn(BATCH_SIZE, TARGET_LEN, D_MODEL)

    encoder_output = torch.randn(
        BATCH_SIZE, SOURCE_LEN, D_MODEL
    )

    target_mask = create_target_mask(
        BATCH_SIZE, TARGET_LEN
    )

    source_mask = create_source_mask(
        BATCH_SIZE, SOURCE_LEN
    )

    future_mask = torch.triu(
        torch.ones(TARGET_LEN, TARGET_LEN, dtype=torch.bool),
        diagonal=1
    )

    with torch.no_grad():

        _, all_self_weights, _ = decoder(
            x,
            encoder_output,
            target_mask,
            source_mask
        )

    for layer_index, weights in enumerate(all_self_weights):

        future_weights = weights.masked_select(
            future_mask.unsqueeze(0).unsqueeze(0)
        )

        assert torch.all(future_weights == 0), (
            f"Layer {layer_index} is attending to future tokens!"
        )

    print("Causal masking test passed!")

def test_source_padding_masking():

    decoder = create_decoder_stack()
    decoder.eval()

    x = torch.randn(BATCH_SIZE, TARGET_LEN, D_MODEL)

    encoder_output = torch.randn(
        BATCH_SIZE, SOURCE_LEN, D_MODEL
    )

    target_mask = create_target_mask(
        BATCH_SIZE, TARGET_LEN
    )

    source_mask = create_source_mask(
        BATCH_SIZE, SOURCE_LEN
    )

    source_mask[:, :, :, -5:] = False

    with torch.no_grad():

        _, _, all_cross_weights = decoder(
            x,
            encoder_output,
            target_mask,
            source_mask
        )

    for layer_index, weights in enumerate(all_cross_weights):

        blocked_weights = weights[..., -5:]

        assert torch.all(blocked_weights == 0), (
            f"Layer {layer_index} attends to padded source tokens!"
        )

    print("Source padding masking test passed!")

def test_independent_parameters():

    decoder = create_decoder_stack()

    for i in range(NUM_LAYERS - 1):

        current_layer = decoder.layers[i]
        next_layer = decoder.layers[i + 1]

        assert (
            current_layer.self_attention.q_proj.weight
            is not next_layer.self_attention.q_proj.weight
        )

        assert (
            current_layer.cross_attention.q_proj.weight
            is not next_layer.cross_attention.q_proj.weight
        )

        assert (
            current_layer.feedforward.fc1.weight
            is not next_layer.feedforward.fc1.weight
        )

    print("Independent parameters test passed!")


def test_independent_addnorm_parameters():

    decoder = create_decoder_stack()

    for layer in decoder.layers:

        norms = [
            layer.addnorm1,
            layer.addnorm2,
            layer.addnorm3
        ]

        for i in range(len(norms)):
            for j in range(i + 1, len(norms)):

                assert (
                    norms[i].layernorm.gamma
                    is not norms[j].layernorm.gamma
                )

                assert (
                    norms[i].layernorm.beta
                    is not norms[j].layernorm.beta
                )

    print("Independent AddNorm parameters test passed!")


def test_backward_propagation():

    decoder = create_decoder_stack()

    x = torch.randn(
        BATCH_SIZE, TARGET_LEN, D_MODEL,
        requires_grad=True
    )

    encoder_output = torch.randn(
        BATCH_SIZE, SOURCE_LEN, D_MODEL,
        requires_grad=True
    )

    target_mask = create_target_mask(
        BATCH_SIZE, TARGET_LEN
    )

    source_mask = create_source_mask(
        BATCH_SIZE, SOURCE_LEN
    )

    output, _, _ = decoder(
        x,
        encoder_output,
        target_mask,
        source_mask
    )

    loss = output.square().mean()

    loss.backward()

    assert x.grad is not None
    assert encoder_output.grad is not None

    for i, layer in enumerate(decoder.layers):

        assert layer.self_attention.q_proj.weight.grad is not None
        assert layer.self_attention.k_proj.weight.grad is not None
        assert layer.self_attention.v_proj.weight.grad is not None

        assert layer.cross_attention.q_proj.weight.grad is not None
        assert layer.cross_attention.k_proj.weight.grad is not None
        assert layer.cross_attention.v_proj.weight.grad is not None

        assert layer.feedforward.fc1.weight.grad is not None
        assert layer.feedforward.fc2.weight.grad is not None

    print("Backward propagation test passed!")



def test_numerical_stability():

    decoder = create_decoder_stack()

    x = torch.randn(
        BATCH_SIZE, TARGET_LEN, D_MODEL
    )

    encoder_output = torch.randn(
        BATCH_SIZE, SOURCE_LEN, D_MODEL
    )

    target_mask = create_target_mask(
        BATCH_SIZE, TARGET_LEN
    )

    source_mask = create_source_mask(
        BATCH_SIZE, SOURCE_LEN
    )

    output, all_self_weights, all_cross_weights = decoder(
        x,
        encoder_output,
        target_mask,
        source_mask
    )

    assert torch.isfinite(output).all()

    for weights in all_self_weights:
        assert torch.isfinite(weights).all()

    for weights in all_cross_weights:
        assert torch.isfinite(weights).all()

    print("Numerical stability test passed!")


def test_batch_size_one():

    decoder = create_decoder_stack()

    x = torch.randn(1, TARGET_LEN, D_MODEL)

    encoder_output = torch.randn(
        1, SOURCE_LEN, D_MODEL
    )

    target_mask = create_target_mask(1, TARGET_LEN)
    source_mask = create_source_mask(1, SOURCE_LEN)

    output, self_weights, cross_weights = decoder(
        x,
        encoder_output,
        target_mask,
        source_mask
    )

    assert output.shape == (1, TARGET_LEN, D_MODEL)
    assert len(self_weights) == NUM_LAYERS
    assert len(cross_weights) == NUM_LAYERS

    print("Batch size one test passed!")



def test_invalid_num_layers():

    with pytest.raises(ValueError):
        create_decoder_stack(num_layers=0)

    with pytest.raises(ValueError):
        create_decoder_stack(num_layers=-1)

    print("Invalid number of layers test passed!")


if __name__ == "__main__":

    test_number_of_layers()
    test_output_shapes()
    test_causal_masking()
    test_source_padding_masking()
    test_independent_parameters()
    test_independent_addnorm_parameters()
    test_backward_propagation()
    test_numerical_stability()
    test_batch_size_one()
    test_invalid_num_layers()

    print("\nAll DecoderStack tests passed!")