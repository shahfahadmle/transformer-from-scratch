import torch
from model.transformer import Transformer


def test_transformer_forward():


    src_vocab_size = 1000
    tgt_vocab_size = 1500

    model = Transformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=64,
        num_heads=4,
        num_layers=2,
        d_ff=128,
        max_len=128,
        dropout=0.1
    )


    batch_size = 2
    src_len = 10
    tgt_len = 8

    src_ids = torch.randint(
        0, src_vocab_size, (batch_size, src_len)
    )

    tgt_ids = torch.randint(
        0, tgt_vocab_size, (batch_size, tgt_len)
    )


    model.eval()

    with torch.no_grad():
        logits = model(src_ids, tgt_ids)

    
    expected_shape = (batch_size, tgt_len, tgt_vocab_size)

    assert logits.shape == expected_shape
    assert torch.isfinite(logits).all()

    print("Transformer forward test passed!")
    print("Output shape:", logits.shape)


if __name__ == "__main__":
    test_transformer_forward()