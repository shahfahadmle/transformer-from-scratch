import torch.optim as optim


def get_transformer_scheduler(optimizer, d_model, warmup_steps):
    if d_model <= 0:
        raise ValueError("d_model must be greater than zero")
    if warmup_steps <= 0:
        raise ValueError("warmup_steps must be greater than zero")

    def lr_lambda(step):
        step = max(step, 1)
        learning_rate = (d_model ** -0.5) * min(
            step ** -0.5,
            step * (warmup_steps ** -1.5)
        )

        return learning_rate

    scheduler = optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lr_lambda
    )

    return scheduler