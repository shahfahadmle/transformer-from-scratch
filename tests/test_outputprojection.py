import torch
from model.output_projection import LinearProjection
VOCAB_SIZE=20000
def create_model():
    return LinearProjection(d_model=512,vocab_size=20000)

def test_output_shape():
    model=create_model()
    x=torch.randn(2,10,512)
    logits=model(x)
    print(logits.shape)
    assert logits.shape==(2,10,20000)
    print("output shape test is passed.")

def different_seq_batch():
    model=create_model()
    x=torch.randn(10,20,512)
    log1=model(x)
    assert log1.shape==(10,20,20000)
    x2=torch.randn(100,5,512)
    log2=model(x2)
    assert log2.shape==(100,5,20000)
    print('Different batch size and sequnce llen test is passed.')


def correct_vocab_dim():
    model=create_model()
    x=torch.randn(2,10,512)
    logits=model(x)
    assert logits.shape(-1)==512

    print('vocabulary dimension test is passed .')

def check_finite_outputz():
    model=create_model()
    x=torch.randn(2,10,512)
    logits=model(x)
    assert torch.isfinite(logits).all()
    print("Infinite and NaN test is passed.")

def backprop_test():
    model=create_model()
    x=torch.randn(3,10,512)

    logits=model(x)
    loss=logits.sum()
    loss.backward()
    totoal_params=sum([p.numel() for p in model.parameter()])
    print(f"total No of trainable paramters is : {totoal_params}")
    print("Backward pass and paramter gradients test is passed.")

def invalid_input_shape():
    model=create_model()
    inputs=torch.randn(3,2,20000)
    assert inputs.shape==(3,2,VOCAB_SIZE)
    output=model(inputs)
    assert output.shape(3,2,VOCAB_SIZE)
    print("Input output validation test is passed")

if __name__=="__main__":
    test_output_shape()
    different_seq_batch()
    backprop_test()
    correct_vocab_dim()
    check_finite_outputz()
    invalid_input_shape()

    print("All tests passed.")