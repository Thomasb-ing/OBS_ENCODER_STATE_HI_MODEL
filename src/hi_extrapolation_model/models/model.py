# models/model.py
import torch
import torch.nn as nn


class ModelTest(nn.Module):
    """
    Architecture :
        x_full [B, T, F_full] --> backbone --> h_seq [B, T, H]
        concat(h_seq, x_context)            --> z [B, T, H + F_context]
        z --> head --> preds [B, T, O]

    Usage:
    - backbone consomme x_full
    - head consomme concat(backbone_output, x_context)
    - prédiction de la target à chaque temps pour chaque batch
    """

    def __init__(
        self,
        encoder:nn.Module,
        backbone: nn.Module,
        head: nn.Module,
        latent_representation : nn.Module=None,
        full_input_key: str = "x_full",
        context_input_key: str = "x_context",
    ):
        super().__init__()
        self.encoder = encoder
        self.backbone = backbone
        self.head = head
        self.full_input_key = full_input_key
        self.context_input_key = context_input_key

    def forward(self, batch: dict, backbone_needed: bool = False, debug: bool = False) -> dict:
        """
        batch attendu :
        {
            "engine_ids": list[str],
            "x_full":    [B, T, F_full],
            "x_context": [B, T, F_context],
            "y":         [B, T, O],         # pas utilisé ici
            "lengths":   [B],
            "mask":      [B, T]
        }
        """
        x_full = batch[self.full_input_key]         # [B, T, F_full]
        x_context = batch[self.context_input_key]   # [B, T, F_context]
        lengths = batch.get("lengths", None)        # [B]
        mask = batch.get("mask", None)              # [B, T]
        engine_ids = batch.get("engine_ids", None)

        # 1) Backbone sur les full features
        # attendu : sortie séquentielle complète [B, T, H]
        backbone_out, _ = self.backbone(
            x_full,
            lengths=lengths,
            mask=mask,
            debug=debug,
        )



        preds = self.head(backbone_out, x_context, mask)    # la fusion est faite dedans si besoin                           # [B, T, O]

        #Optionnel : remettre à zéro les zones paddées
        if mask is not None:
            preds = preds.masked_fill(~mask.unsqueeze(-1), 0.0)
        return_obj = {
            "preds": preds,
            "backbone_out": backbone_out,
        }
        if debug:
            return_obj.update({
                "backbone_out": backbone_out,
                "fused": torch.cat([backbone_out, x_context], dim=-1),
                "lengths": lengths,
                "mask": mask,
                "engine_ids": engine_ids,
            })
        return return_obj


    @staticmethod
    def masked_mse_loss(
        preds: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        preds   : [B, T, O]
        targets : [B, T, O]
        mask    : [B, T] bool
        """
        mask = mask.unsqueeze(-1).float()  # [B, T, 1]
        sq_err = (preds - targets) ** 2
        sq_err = sq_err * mask

        denom = mask.sum() * preds.size(-1)
        denom = denom.clamp_min(1.0)

        return sq_err.sum() / denom


class ModelContextOnly(nn.Module):
    """
    Architecture :
        x_full [B, T, F_full] --> backbone --> h_seq [B, T, H]
        concat(h_seq, x_context)            --> z [B, T, H + F_context]
        z --> head --> preds [B, T, O]

    Usage:
    - backbone consomme x_full
    - head consomme concat(backbone_output, x_context)
    - prédiction de la target à chaque temps pour chaque batch
    """

    def __init__(
        self,
        head: nn.Module,
        encoder:nn.Module=None,
        backbone: nn.Module=None,
        latent_representation : nn.Module = None,
        full_input_key: str = "x_full",
        context_input_key: str = "x_context",
    ):
        super().__init__()
        self.encoder = encoder
        self.backbone = backbone
        self.head = head
        self.full_input_key = full_input_key
        self.context_input_key = context_input_key

    def forward(self, batch: dict, debug: bool =False) -> dict:
        """
        batch attendu :
        {
            "engine_ids": list[str],
            "x_full":    [B, T, F_full],
            "x_context": [B, T, F_context],
            "y":         [B, T, O],         # pas utilisé ici
            "lengths":   [B],
            "mask":      [B, T]
        }
        """
        x_full = batch[self.full_input_key]         # [B, T, F_full]
        x_context = batch[self.context_input_key]   # [B, T, F_context]
        lengths = batch.get("lengths", None)        # [B]
        mask = batch.get("mask", None)              # [B, T]
        engine_ids = batch.get("engine_ids", None)


        # 3) Régression timestep-wise
        preds = self.head(None, x_context, mask)                               # [B, T, O]

        # 4) Optionnel : remettre à zéro les zones paddées
        if mask is not None:
            preds = preds.masked_fill(~mask.unsqueeze(-1), 0.0)
            
        if debug:
            return {
                "preds": preds,
                "backbone_out": None,
                "lengths": lengths,
                "mask": mask,
                "engine_ids": engine_ids,
            }
        return {
            "preds": preds,
            }


    @staticmethod
    def masked_mse_loss(
        preds: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        preds   : [B, T, O]
        targets : [B, T, O]
        mask    : [B, T] bool
        """
        mask = mask.unsqueeze(-1).float()  # [B, T, 1]
        sq_err = (preds - targets) ** 2
        sq_err = sq_err * mask

        denom = mask.sum() * preds.size(-1)
        denom = denom.clamp_min(1.0)

        return sq_err.sum() / denom





class ModelDicLearning(nn.Module):
    def __init__(
        self,
        encoder:nn.Module,
        backbone: nn.Module,
        head: nn.Module,
        latent_representation : nn.Module,
        full_input_key: str = "x_full",
        context_input_key: str = "x_context",
    ):
        super().__init__()
        if latent_representation is None:
            raise ValueError("ModelDicLearning requires a latent_representation module.")
        self.encoder = encoder
        self.backbone = backbone
        self.head = head
        self.latent_representation = latent_representation
        self.full_input_key = full_input_key
        self.context_input_key = context_input_key

    def forward(self, batch: dict, backbone_needed: bool = False, debug: bool = False) -> dict:
        """
        batch attendu :
        {
            "engine_ids": list[str],
            "x_full":    [B, T, F_full],
            "x_context": [B, T, F_context],
            "y":         [B, T, O],         # pas utilisé ici
            "lengths":   [B],
            "mask":      [B, T]
        }
        """
        x_full = batch[self.full_input_key]         # [B, T, F_full]
        x_context = batch[self.context_input_key]   # [B, T, F_context]
        lengths = batch.get("lengths", None)        # [B]
        mask = batch.get("mask", None)              # [B, T]
        engine_ids = batch.get("engine_ids", None)

        # 1) Backbone sur les full features
        # attendu : sortie séquentielle complète [B, T, H]
        z, _ = self.backbone(
            x_full,
            lengths=lengths,
            mask=mask,
            debug=debug,
        )

        # backbone_out est la sortie du RNN qui devient alors les coefficients d'une représentation learning sparse


        dictionary_out = self.latent_representation(z, x_context)
        z_next_hat = dictionary_out["z_next_hat"]

        preds = self.head(z, x_context, mask)    # la fusion est faite dedans si besoin                           # [B, T, O]

        #Optionnel : remettre à zéro les zones paddées
        if mask is not None:
            preds = preds.masked_fill(~mask.unsqueeze(-1), 0.0)
        return_obj = {
            "preds": preds,
            "backbone_out": z,
            "z_next_hat": z_next_hat,
            "z_hat": z_next_hat,
            "dictionary_out": dictionary_out,
            "dictionary_alpha": dictionary_out["alpha"],
            "dictionary_gate": dictionary_out["gate"],
            "dictionary_atoms": dictionary_out["degradation_atoms"],
            "dictionary_delta": dictionary_out["delta_usure"],
        }
        if debug:
            return_obj.update({
                "fused": torch.cat([z, x_context], dim=-1),
                "lengths": lengths,
                "mask": mask,
                "engine_ids": engine_ids,
            })
        return return_obj





class ModelStateOnly(nn.Module):
    """
    Architecture:
        x_full [B, T, F_full] --> backbone --> h_seq [B, T, H]
        h_seq --> head --> preds [B, T, O]

    Usage:
    - backbone consumes x_full
    - head consumes only the recurrent state sequence
    """

    def __init__(
        self,
        encoder: nn.Module,
        backbone: nn.Module,
        head: nn.Module,
        latent_representation : nn.Module = None,
        full_input_key: str = "x_full",
        context_input_key: str = "x_context",
    ):
        super().__init__()
        self.encoder = encoder
        self.backbone = backbone
        self.head = head
        self.full_input_key = full_input_key
        self.context_input_key = context_input_key

    def forward(self, batch: dict, debug: bool = False) -> dict:
        x_full = batch[self.full_input_key]
        lengths = batch.get("lengths", None)
        mask = batch.get("mask", None)
        engine_ids = batch.get("engine_ids", None)

        backbone_out, _ = self.backbone(
            x_full,
            lengths=lengths,
            mask=mask,
            debug=debug,
        )

        preds = self.head(backbone_out, context=None, mask=mask)

        if mask is not None:
            preds = preds.masked_fill(~mask.unsqueeze(-1), 0.0)

        if debug:
            return {
                "preds": preds,
                "backbone_out": backbone_out,
                "fused": backbone_out,
                "lengths": lengths,
                "mask": mask,
                "engine_ids": engine_ids,
            }

        return {"preds": preds}

    @staticmethod
    def masked_mse_loss(
        preds: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        mask = mask.unsqueeze(-1).float()
        sq_err = (preds - targets) ** 2
        sq_err = sq_err * mask

        denom = mask.sum() * preds.size(-1)
        denom = denom.clamp_min(1.0)

        return sq_err.sum() / denom



class SVLSTM(nn.Module):
    """
    Architecture :
        x_full [B, T, F_full] --> backbone --> h_seq [B, T, H]
        concat(h_seq, x_context)            --> z [B, T, H + F_context]
        z --> head --> preds [B, T, O]

    Usage:
    - backbone consomme x_full
    - head consomme concat(backbone_output, x_context)
    - prédiction de la target à chaque temps pour chaque batch
    """

    def __init__(
        self,
        encoder:nn.Module,
        backbone: nn.Module,
        head: nn.Module,
        latent_representation : nn.Module = None,
        full_input_key: str = "x_full",
        context_input_key: str = "x_context",
    ):
        super().__init__()
        self.encoder = encoder
        self.backbone = backbone
        self.head = head
        self.full_input_key = full_input_key
        self.context_input_key = context_input_key

    def forward(self, batch: dict, state=None, return_state:bool=False, debug: bool =False) -> dict:
        """
        batch attendu :
        {
            "engine_ids": list[str],
            "x_full":    [B, T, F_full],
            "x_context": [B, T, F_context],
            "y":         [B, T, O],         # pas utilisé ici
            "lengths":   [B],
            "mask":      [B, T]
        }
        """
        x_full = batch[self.full_input_key]         # [B, T, F_full]
        x_context = batch[self.context_input_key]   # [B, T, F_context]
        lengths = batch.get("lengths", None)        # [B]
        mask = batch.get("mask", None)              # [B, T]
        engine_ids = batch.get("engine_ids", None)

        # 1) Backbone sur les full features
        # attendu : sortie séquentielle complète [B, T, H] + état final
        backbone_out, final_state = self.backbone(
            x_full,
            lengths=lengths,
            mask=mask,
            h0=state,
        )

        # 2) Concaténation avec x_context
        fused = torch.cat([backbone_out, x_context], dim=-1)   # [B, T, H + F_context]

        # 3) Régression timestep-wise
        preds = self.head(fused)                               # [B, T, O]

        # 4) Optionnel : remettre à zéro les zones paddées
        if mask is not None:
            preds = preds.masked_fill(~mask.unsqueeze(-1), 0.0)
            
        out = {
            "preds": preds,
        }

        if return_state:
            out["final_state"] = final_state

        if debug:
            out.update({
                "backbone_out": backbone_out,
                "fused": fused,
                "lengths": lengths,
                "mask": mask,
                "engine_ids": engine_ids,
            })
        return out

    @staticmethod
    def masked_mse_loss(
        preds: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        preds   : [B, T, O]
        targets : [B, T, O]
        mask    : [B, T] bool
        """
        mask = mask.unsqueeze(-1).float()  # [B, T, 1]
        sq_err = (preds - targets) ** 2
        sq_err = sq_err * mask

        denom = mask.sum() * preds.size(-1)
        denom = denom.clamp_min(1.0)

        return sq_err.sum() / denom
