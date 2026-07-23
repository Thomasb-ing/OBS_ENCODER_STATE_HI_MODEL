import torch
import torch.nn.functional as F
import torch.nn as nn

from hi_extrapolation_model.models.transition import (
    ResidualLatentTransition,
    HistoryLatentTransition,
    build_latent_history,
)


class LossModule(nn.Module):
    def forward(self, outputs, batch, epoch=None):
        raise NotImplementedError

class MaskedMSELoss(LossModule):
    def forward(self, outputs, batch, epoch=None):
        loss = masked_mse_loss(
            outputs["preds"],
            batch["y"],
            batch["mask"],
        )
        return loss, {"pred_loss": loss}


class CallablePredictionLoss(LossModule):
    def __init__(self, loss_fn):
        super().__init__()
        self.loss_fn = loss_fn

    def forward(self, outputs, batch, epoch=None):
        loss = self.loss_fn(outputs["preds"], batch["y"], batch["mask"])
        return loss, {"pred_loss": loss, "loss": loss}
      
def masked_mse_loss(y_pred, y_true, mask):
    # y_pred, y_true: [B, T, F]
    # mask: [B, T]
    mask = mask.unsqueeze(-1).expand_as(y_pred)
    diff2 = (y_pred - y_true) ** 2
    diff2 = diff2[mask]
    return diff2.mean()




def _build_latent_history_mask(mask, tau):
    mask_windows = mask.unfold(dimension=1, size=tau, step=1)
    mask_windows = mask_windows[:, :-1]
    history_valid = mask_windows.all(dim=-1)
    target_valid = mask[:, tau:]
    return history_valid & target_valid


def latent_transition_loss(z, context, mask, transition_model, tau=1):
    tau = int(tau)
    if tau < 1:
        raise ValueError("tau must be >= 1.")
    if z.size(1) <= tau:
        return z.sum() * 0.0

    z_history = build_latent_history(z, tau=tau)
    z_next = z[:, tau:, :].detach()
    c_next = context[:, tau - 1:-1, :]
    valid_mask = _build_latent_history_mask(mask, tau=tau)

    if not valid_mask.any():
        return z.sum() * 0.0

    pred_next = transition_model(z_history[valid_mask], c_next[valid_mask])
    return F.mse_loss(pred_next, z_next[valid_mask])


class LatentTransitionLoss(LossModule):
    def __init__(
        self,
        state_dim,
        context_dim,
        hidden_dim=64,
        layers=2,
        dropout=0.05,
        gamma=0.1,
        weight=1.0,
        warmup_epochs=0,
        rampup_epochs=0,
        tau=1,
        eps=1e-8,
        delta=0.05,
        lambda_markov=1.0,
    ):
        super().__init__()
        self.weight = float(weight)
        self.warmup_epochs = int(warmup_epochs)
        self.rampup_epochs = int(rampup_epochs)
        self.transition = ResidualLatentTransition(
            state_dim=state_dim,
            context_dim=context_dim,
            hidden_dim=hidden_dim,
            layers=layers,
            dropout=dropout,
            gamma=gamma,
        )
        self.tau = int(tau)
        self.eps = float(eps)
        self.delta = float(delta)
        self.lambda_markov = float(lambda_markov)
        if self.tau > 1:
            self.transition_with_past = HistoryLatentTransition(state_dim*self.tau,state_dim, context_dim, hidden_dim)  # prenden entré tau * la taille de l'état caché

    def current_weight(self, epoch):
        if epoch is None:
            return self.weight
        if epoch <= self.warmup_epochs:
            return 0.0
        if self.rampup_epochs <= 0:
            return self.weight

        ramp_step = min(epoch - self.warmup_epochs, self.rampup_epochs)
        return self.weight * ramp_step / self.rampup_epochs

    def forward(self, outputs, batch, epoch=None):
        if "backbone_out" not in outputs or outputs["backbone_out"] is None:
            raise ValueError("LatentTransitionLoss requires outputs['backbone_out'].")

        weight = self.current_weight(epoch)

        if self.tau > 1:
            z_aligned = outputs["backbone_out"][:, self.tau - 1:, :]
            context_aligned = batch["x_context"][:, self.tau - 1:, :]
            mask_aligned = batch["mask"][:, self.tau - 1:]

            loss_no_past = latent_transition_loss(
                z=z_aligned,
                context=context_aligned,
                mask=mask_aligned,
                transition_model=self.transition,
                tau=1,
            )

            loss_with_past = latent_transition_loss(
                z=outputs["backbone_out"],
                context=batch["x_context"],
                mask=batch["mask"],
                transition_model=self.transition_with_past,
                tau=self.tau,
            )


            gain_hist = (loss_no_past - loss_with_past) / (loss_no_past + self.eps)

            markov_penalty = torch.relu(gain_hist - self.delta)

            loss_markov = loss_no_past + self.lambda_markov * markov_penalty

            return loss_markov * weight, {
                                "markov_loss": loss_markov,
                                "latent_transition_loss": loss_no_past,
                                "latent_transition_with_past_loss": loss_with_past,
                                "latent_transition_history_gain": gain_hist,
                                "latent_transition_markov_penalty": markov_penalty,
                                "latent_transition_weight": weight,
                                }

        loss_no_past = latent_transition_loss(
            z=outputs["backbone_out"],
            context=batch["x_context"],
            mask=batch["mask"],
            transition_model=self.transition,
            tau=1,
        )

        # Si on utilise pas la comparaions par apport a la loss avec past
        return weight * loss_no_past, {
            "latent_transition_loss": loss_no_past,
            "latent_transition_weight": weight,
        }




class TrainingObjective(nn.Module):
    def __init__(self, primary_loss: nn.Module, auxiliary_losses: dict[str, nn.Module] | None = None):
        super().__init__()
        self.primary_loss = primary_loss
        self.auxiliary_losses = nn.ModuleDict(auxiliary_losses or {})

    def forward(self, outputs, batch, epoch=None):
        total_loss, logs = self.primary_loss(outputs, batch, epoch=epoch)

        logs = dict(logs)
        logs["loss"] = total_loss

        for name, loss_module in self.auxiliary_losses.items():
            aux_loss, aux_logs = loss_module(outputs, batch, epoch=epoch)
            total_loss = total_loss + aux_loss
            logs.update(aux_logs)

        logs["loss"] = total_loss
        return total_loss, logs
