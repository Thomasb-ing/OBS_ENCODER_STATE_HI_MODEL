# FONCTIONS COLLATES

import torch
from torch.nn.utils.rnn import pad_sequence

def engine_collate_fn(batch):
    x_full = [b["x_full"] for b in batch]
    x_obs = [b["x_obs"] for b in batch]
    y = [b["y"] for b in batch]
    lengths = torch.tensor([b["length"] for b in batch], dtype=torch.long)
    engine_ids = [b["engine_id"] for b in batch]

    x_full_pad = pad_sequence(x_full, batch_first=True, padding_value=0.0)
    x_obs_pad = pad_sequence(x_obs, batch_first=True, padding_value=0.0)
    y_pad = pad_sequence(y, batch_first=True, padding_value=0.0)

    max_len = x_full_pad.shape[1]
    mask = torch.arange(max_len).unsqueeze(0) < lengths.unsqueeze(1)

    return {
        "x_full": x_full_pad,
        "x_obs": x_obs_pad,
        "y": y_pad,
        "lengths": lengths,
        "mask": mask,
        "engine_ids": engine_ids,
    }