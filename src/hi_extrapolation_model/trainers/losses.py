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



class DictionaryDynamicsLoss(LossModule):
    def __init__(self, weight=1.0, warmup_epochs=0, rampup_epochs=0):
        super().__init__()
        self.weight = float(weight)
        self.warmup_epochs = int(warmup_epochs)
        self.rampup_epochs = int(rampup_epochs)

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
            raise ValueError("DictionaryDynamicsLoss requires outputs['backbone_out'].")
        if "z_next_hat" not in outputs or outputs["z_next_hat"] is None:
            raise ValueError("DictionaryDynamicsLoss requires outputs['z_next_hat'].")


        z_next_hat = outputs["z_next_hat"]
        z = outputs["backbone_out"]
        valid_pair_mask = batch["mask"][:, :-1] & batch["mask"][:, 1:]
        weight = self.current_weight(epoch)

        # comparer z_next_hat[:,:-1] à z[:,1:].detach() avec mask[:, :-1] & mask[:, 1:]

        if z.size(1) <= 1 or not valid_pair_mask.any():
            loss = z.sum() * 0.0
        else:
            loss = masked_mse_loss(
                z_next_hat[:, :-1],
                z[:, 1:].detach(),
                valid_pair_mask,
            )

        return weight * loss, {
            "dictionary_dynamics_loss": loss,
            "dictionary_dynamics_weight": weight,
        }






class DictionarySparsityLoss(LossModule):
    def __init__(self, weight=1.0, warmup_epochs=0, rampup_epochs=0, mode="l1_alpha"):
        super().__init__()
        self.weight = float(weight)
        self.warmup_epochs = int(warmup_epochs)
        self.rampup_epochs = int(rampup_epochs)
        self.mode = mode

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
        dictionary_out = outputs.get("dictionary_out")
        if dictionary_out is None:
            raise ValueError("DictionarySparsityLoss requires outputs['dictionary_out'].")

        if self.mode == "l1_alpha":
            value = dictionary_out["alpha"].abs()
        elif self.mode == "l0_probability":
            value = dictionary_out["l0_probability"]
        elif self.mode == "gate":
            value = dictionary_out["gate"]
        else:
            raise ValueError(f"Unknown dictionary sparsity mode: {self.mode}")

        mask = batch.get("mask")
        if mask is None:
            sparsity_loss = value.mean()
            active_atoms = dictionary_out["gate"].sum(dim=-1).float().mean()
        elif not mask.any():
            sparsity_loss = value.sum() * 0.0
            active_atoms = value.sum() * 0.0
        else:
            sparsity_loss = value[mask].mean()
            active_atoms = dictionary_out["gate"].sum(dim=-1).float()[mask].mean()

        weight = self.current_weight(epoch)
        return weight * sparsity_loss, {
            "dictionary_sparsity_loss": sparsity_loss,
            "dictionary_sparsity_weight": weight,
            "dictionary_active_atoms_mean": active_atoms,
        }


class DictionaryAtomDiversityLoss(LossModule):
    def __init__(
        self,
        weight=1.0,
        warmup_epochs=0,
        rampup_epochs=0,
        mode="squared_cosine",
        margin=0.0,
        eps=1e-8,
    ):
        super().__init__()
        self.weight = float(weight)
        self.warmup_epochs = int(warmup_epochs)
        self.rampup_epochs = int(rampup_epochs)
        self.mode = mode
        self.margin = float(margin)
        self.eps = float(eps)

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
        dictionary_out = outputs.get("dictionary_out")
        if dictionary_out is None:
            raise ValueError("DictionaryAtomDiversityLoss requires outputs['dictionary_out'].")

        atoms = dictionary_out.get("degradation_atoms")
        if atoms is None:
            raise ValueError("DictionaryAtomDiversityLoss requires dictionary_out['degradation_atoms'].")

        if atoms.size(0) <= 1:
            diversity_loss = atoms.sum() * 0.0
            mean_abs_cosine = atoms.sum() * 0.0
            max_abs_cosine = atoms.sum() * 0.0
        else:
            atoms = F.normalize(atoms, dim=-1, eps=self.eps)
            gram = atoms @ atoms.transpose(0, 1)
            offdiag_mask = ~torch.eye(
                gram.size(0),
                device=gram.device,
                dtype=torch.bool,
            )
            offdiag = gram[offdiag_mask]
            abs_offdiag = offdiag.abs()

            if self.mode == "squared_cosine":
                diversity_loss = offdiag.pow(2).mean()
            elif self.mode == "abs_cosine":
                diversity_loss = abs_offdiag.mean()
            elif self.mode == "hinge_abs_cosine":
                diversity_loss = torch.relu(abs_offdiag - self.margin).pow(2).mean()
            else:
                raise ValueError(f"Unknown dictionary atom diversity mode: {self.mode}")

            mean_abs_cosine = abs_offdiag.mean()
            max_abs_cosine = abs_offdiag.max()

        weight = self.current_weight(epoch)
        return weight * diversity_loss, {
            "dictionary_atom_diversity_loss": diversity_loss,
            "dictionary_atom_diversity_weight": weight,
            "dictionary_atom_mean_abs_cosine": mean_abs_cosine,
            "dictionary_atom_max_abs_cosine": max_abs_cosine,
        }


class DictionaryAlphaSmoothnessLoss(LossModule):
    def __init__(
        self,
        weight=1.0,
        warmup_epochs=0,
        rampup_epochs=0,
        target="alpha",
        mode="l1",
        beta=1.0,
    ):
        super().__init__()
        self.weight = float(weight)
        self.warmup_epochs = int(warmup_epochs)
        self.rampup_epochs = int(rampup_epochs)
        self.target = target
        self.mode = mode
        self.beta = float(beta)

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
        dictionary_out = outputs.get("dictionary_out")
        if dictionary_out is None:
            raise ValueError("DictionaryAlphaSmoothnessLoss requires outputs['dictionary_out'].")

        value = dictionary_out.get(self.target)
        if value is None:
            raise ValueError(f"DictionaryAlphaSmoothnessLoss requires dictionary_out['{self.target}'].")

        if value.size(1) <= 1:
            smoothness_loss = value.sum() * 0.0
            mean_abs_step = value.sum() * 0.0
        else:
            diff = value[:, 1:] - value[:, :-1]
            mask = batch.get("mask")
            if mask is not None:
                valid_pair_mask = mask[:, 1:] & mask[:, :-1]
                if not valid_pair_mask.any():
                    smoothness_loss = value.sum() * 0.0
                    mean_abs_step = value.sum() * 0.0
                    weight = self.current_weight(epoch)
                    return weight * smoothness_loss, {
                        "dictionary_alpha_smoothness_loss": smoothness_loss,
                        "dictionary_alpha_smoothness_weight": weight,
                        "dictionary_alpha_mean_abs_step": mean_abs_step,
                    }
                diff = diff[valid_pair_mask]
            else:
                diff = diff.reshape(-1, diff.size(-1))

            if self.mode == "l1":
                smoothness_loss = diff.abs().mean()
            elif self.mode in {"l2", "mse"}:
                smoothness_loss = diff.pow(2).mean()
            elif self.mode == "huber":
                smoothness_loss = F.smooth_l1_loss(
                    diff,
                    torch.zeros_like(diff),
                    beta=self.beta,
                )
            else:
                raise ValueError(f"Unknown dictionary alpha smoothness mode: {self.mode}")

            mean_abs_step = diff.abs().mean()

        weight = self.current_weight(epoch)
        return weight * smoothness_loss, {
            "dictionary_alpha_smoothness_loss": smoothness_loss,
            "dictionary_alpha_smoothness_weight": weight,
            "dictionary_alpha_mean_abs_step": mean_abs_step,
        }


class DictionaryMonotonicityLoss(LossModule):
    def __init__(
        self,
        weight=1.0,
        warmup_epochs=0,
        rampup_epochs=0,
        target="alpha_sum",
        margin=0.0,
    ):
        super().__init__()
        self.weight = float(weight)
        self.warmup_epochs = int(warmup_epochs)
        self.rampup_epochs = int(rampup_epochs)
        self.target = target
        self.margin = float(margin)

    def current_weight(self, epoch):
        if epoch is None:
            return self.weight
        if epoch <= self.warmup_epochs:
            return 0.0
        if self.rampup_epochs <= 0:
            return self.weight

        ramp_step = min(epoch - self.warmup_epochs, self.rampup_epochs)
        return self.weight * ramp_step / self.rampup_epochs

    def _value(self, dictionary_out):
        if self.target == "alpha":
            return dictionary_out["alpha"]
        if self.target == "alpha_sum":
            return dictionary_out["alpha"].sum(dim=-1, keepdim=True)
        if self.target == "delta_norm":
            return dictionary_out["delta_usure"].norm(dim=-1, keepdim=True)
        if self.target == "z_degradation_norm":
            return dictionary_out["z_degradation"].norm(dim=-1, keepdim=True)
        raise ValueError(f"Unknown dictionary monotonicity target: {self.target}")

    def forward(self, outputs, batch, epoch=None):
        dictionary_out = outputs.get("dictionary_out")
        if dictionary_out is None:
            raise ValueError("DictionaryMonotonicityLoss requires outputs['dictionary_out'].")

        value = self._value(dictionary_out)

        if value.size(1) <= 1:
            monotonicity_loss = value.sum() * 0.0
            violation_fraction = value.sum() * 0.0
        else:
            violation = torch.relu(value[:, :-1] - value[:, 1:] + self.margin)
            mask = batch.get("mask")
            if mask is not None:
                valid_pair_mask = mask[:, 1:] & mask[:, :-1]
                if not valid_pair_mask.any():
                    monotonicity_loss = value.sum() * 0.0
                    violation_fraction = value.sum() * 0.0
                    weight = self.current_weight(epoch)
                    return weight * monotonicity_loss, {
                        "dictionary_monotonicity_loss": monotonicity_loss,
                        "dictionary_monotonicity_weight": weight,
                        "dictionary_monotonicity_violation_fraction": violation_fraction,
                    }
                violation = violation[valid_pair_mask]
            else:
                violation = violation.reshape(-1, violation.size(-1))

            monotonicity_loss = violation.mean()
            violation_fraction = (violation > 0.0).to(violation.dtype).mean()

        weight = self.current_weight(epoch)
        return weight * monotonicity_loss, {
            "dictionary_monotonicity_loss": monotonicity_loss,
            "dictionary_monotonicity_weight": weight,
            "dictionary_monotonicity_violation_fraction": violation_fraction,
        }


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
