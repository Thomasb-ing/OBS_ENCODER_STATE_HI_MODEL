import torch
from .utils import move_batch_to_device

class StateSpaceMonitor:
    def __init__(self, max_batches=1, max_points=5000, writer=None):
        self.max_batches = max_batches
        self.max_points = max_points
        self.writer = writer

    @torch.no_grad()
    def inspect(self, model, loader, device, epoch, val_loss):
        model.eval()

        states = []
        targets = []
        preds = []
        engine_ids = []

        for batch_idx, batch in enumerate(loader):
            if batch_idx >= self.max_batches:
                break

            batch = move_batch_to_device(batch, device)
            out = model(batch, debug=True)

            h = out["backbone_out"]      # [B, T, H] espace d'état GRU
            mask = batch["mask"]         # [B, T]

            states.append(h[mask].detach().cpu())
            targets.append(batch["y"][mask].detach().cpu())
            preds.append(out["preds"][mask].detach().cpu())

        states = torch.cat(states, dim=0)
        targets = torch.cat(targets, dim=0)
        preds = torch.cat(preds, dim=0)

        return {
            "state_norm": states.norm(dim=-1).mean().item(),
            "state_std": states.std(dim=0).mean().item(),
            "val_loss": val_loss,
        }