import torch

def get_device():
    device='cuda' if torch.cuda.is_available() else 'cpu'
    print(f"{device} is selected for your training.")
    return device

if __name__=="__main__":
    get_device()