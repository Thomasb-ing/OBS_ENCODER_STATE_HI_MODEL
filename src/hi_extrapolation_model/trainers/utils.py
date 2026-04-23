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
    def __init__(self, metric_names=None):
        metric_names = metric_names or []
        self.sums = {"loss": 0.0, **{name: 0.0 for name in metric_names}}
        self.counts = {"loss": 0, **{name: 0 for name in metric_names}}

    def update(self, name, value, n=1):
        self.sums[name] += value * n
        self.counts[name] += n

    def compute(self):
        return {
            name: self.sums[name] / max(self.counts[name], 1)
            for name in self.sums
        }


def save_checkpoint(model, optimizer, scheduler, epoch, path):
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": None if scheduler is None else scheduler.state_dict(),
        },
        path,
    )