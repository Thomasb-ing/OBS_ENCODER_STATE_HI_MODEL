# FONCTIONS COLLATES

import torch
from torch.nn.utils.rnn import pad_sequence


def engine_collate_fn(batch):
    engine_ids = [item["engine_id"] for item in batch]
    x_full_list = [item["x_full"] for item in batch]
    x_context_list = [item["x_context"] for item in batch]
    y_list = [item["y"] for item in batch]
    lengths = torch.tensor([item["length"] for item in batch], dtype=torch.long)

    x_full = pad_sequence(x_full_list, batch_first=True, padding_value=0.0)
    x_context = pad_sequence(x_context_list, batch_first=True, padding_value=0.0)
    y = pad_sequence(y_list, batch_first=True, padding_value=0.0)

    rul_eff = None
    if all("rul_eff" in item for item in batch):
        rul_eff = pad_sequence(
            [item["rul_eff"] for item in batch],
            batch_first=True,
            padding_value=0.0,
        )

    max_len = x_full.shape[1]
    mask = torch.arange(max_len).unsqueeze(0) < lengths.unsqueeze(1)

    result = {
        "engine_ids": engine_ids,
        "x_full": x_full,
        "x_context": x_context,
        "y": y,
        "lengths": lengths,
        "mask": mask,
    }
    if rul_eff is not None:
        result["rul_eff"] = rul_eff
    return result
