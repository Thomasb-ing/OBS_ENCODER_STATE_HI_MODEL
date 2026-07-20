from dataclasses import asdict

import torch

def move_batch_to_device(batch, device):
    moved = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            moved[key] = value.to(device, non_blocking=True)
        else:
            moved[key] = value
    return moved


class EpochTracker:
    def __init__(self, metric_names=None, device=None):
        metric_names = metric_names or []
        self.device = torch.device(device) if device is not None else None
        names = ["loss",*metric_names]

        self.sums = {name: torch.zeros((),device=self.device) for name in names}
        self.counts = {name: torch.zeros((),device=self.device) for name in names}

    def update(self, name, value, n=1):
        if name not in self.sums:
            device = self.device
            if device is None and torch.is_tensor(value):
                device = value.device
            self.sums[name] = torch.zeros((), device=device)
            self.counts[name] = torch.zeros((), device=device)

        if not torch.is_tensor(value):
            value = torch.tensor(value, device=self.sums[name].device)
        else:
            value = value.detach()
            
        self.sums[name] += value * n
        self.counts[name] += n

    def compute(self):
        return {
            name: (self.sums[name] / self.counts[name].clamp_min(1)).item()
            for name in self.sums
        }


def save_checkpoint(
      model,
      optimizer,
      scheduler,
      epoch,
      path,
      objective=None,
      best_score=None,
      monitor=None,
      monitor_mode=None,
      history=None,
      config=None,
  ):
      

    from dataclasses import asdict, is_dataclass
    if is_dataclass(config):
        config = asdict(config)
    
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "objective_state_dict": None if objective is None else objective.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": None if scheduler is None else scheduler.state_dict(),
            "best_score": best_score,
            "monitor": monitor,
            "monitor_mode": monitor_mode,
            "history": history,
            "config": config,
        },
        path,
    )


# checkpoint = torch.load(path, map_location=device)

# model.load_state_dict(checkpoint["model_state_dict"])
# optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

# if scheduler is not None and checkpoint["scheduler_state_dict"] is not None:
#     scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

# start_epoch = checkpoint["epoch"] + 1
# best_score = checkpoint["best_score"]
# history = checkpoint["history"]
