import torch

def masked_mse_loss(y_pred, y_true, mask):
    # y_pred, y_true: [B, T, F]
    # mask: [B, T]
    mask = mask.unsqueeze(-1).expand_as(y_pred)
    diff2 = (y_pred - y_true) ** 2
    diff2 = diff2[mask]
    return diff2.mean()