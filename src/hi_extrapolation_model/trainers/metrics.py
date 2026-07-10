import torch


def masked_mae(y_pred, y_true, mask):
    mask = mask.unsqueeze(-1).expand_as(y_pred)
    return torch.abs(y_pred - y_true)[mask].mean()


METRICS = {
    "masked_mae": masked_mae,
}
