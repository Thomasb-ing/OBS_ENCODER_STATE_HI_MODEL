import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def sparsemax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    shifted = logits - logits.max(dim=dim, keepdim=True).values
    sorted_logits = torch.sort(shifted, descending=True, dim=dim).values
    cssv = torch.cumsum(sorted_logits, dim=dim)
    rhos = torch.arange(1, logits.shape[dim] + 1, device=logits.device, dtype=logits.dtype)
    shape = [1] * logits.dim()
    shape[dim] = -1
    rhos = rhos.view(shape)
    support = 1 + rhos * sorted_logits > cssv
    k = support.sum(dim=dim, keepdim=True).clamp_min(1)
    tau = (cssv.gather(dim, k - 1) - 1) / k.to(logits.dtype)
    return torch.clamp(shifted - tau, min=0.0)


def entmax15(logits: torch.Tensor, dim: int = -1, n_iter: int = 50) -> torch.Tensor:
    shifted = logits - logits.max(dim=dim, keepdim=True).values
    tau_lo = shifted.min(dim=dim, keepdim=True).values - 2.0
    tau_hi = shifted.max(dim=dim, keepdim=True).values
    for _ in range(n_iter):
        tau = (tau_lo + tau_hi) / 2
        probs = torch.clamp(0.5 * (shifted - tau), min=0.0) ** 2
        mass = probs.sum(dim=dim, keepdim=True)
        tau_lo = torch.where(mass > 1.0, tau, tau_lo)
        tau_hi = torch.where(mass <= 1.0, tau, tau_hi)
    probs = torch.clamp(0.5 * (shifted - tau_hi), min=0.0) ** 2
    return probs / (probs.sum(dim=dim, keepdim=True) + 1e-8)


class DictionnaryRepresentation(nn.Module):
    """fais une séparation entre context et degradtion vector basis"""
    def __init__(
        self,
        latent_dim: int,
        context_dim: int,
        # n_context_atoms: int,
        n_degradation_atoms: int,
        hidden_dim: int,
        sparsity_mode: str = "softplus",
        topk: int = 2,
        hard_concrete_temperature: float = 0.67,
        hard_concrete_gamma: float = -0.1,
        hard_concrete_zeta: float = 1.1,
        hard_concrete_gate_bias: float = 1.5,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.context_dim = context_dim
        # self.n_context_atoms = n_context_atoms
        self.n_degradation_atoms = n_degradation_atoms
        self.sparsity_mode = sparsity_mode
        self.topk = int(topk)
        self.hard_concrete_temperature = float(hard_concrete_temperature)
        self.hard_concrete_gamma = float(hard_concrete_gamma)
        self.hard_concrete_zeta = float(hard_concrete_zeta)

        # self.context_encoder = nn.Linear(context_dim, n_context_atoms)
        self.degradation_encoder = nn.Sequential(
            nn.Linear(latent_dim + context_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_degradation_atoms),
        )
        self.alpha_scale_encoder = nn.Sequential(
            nn.Linear(latent_dim + context_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.constant_(self.alpha_scale_encoder[-1].bias, 1.25)
        self.gate_encoder = nn.Sequential(
            nn.Linear(latent_dim + context_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_degradation_atoms),
        )
        nn.init.constant_(self.gate_encoder[-1].bias, hard_concrete_gate_bias)
        # self.context_atoms = nn.Parameter(torch.randn(n_context_atoms, latent_dim) * 0.08)
        self.degradation_atoms = nn.Parameter(torch.randn(n_degradation_atoms, latent_dim) * 0.08)
        self.bias = nn.Parameter(torch.zeros(latent_dim))
        self.logit_bias = nn.Parameter(torch.zeros(n_degradation_atoms))
        self.logit_scale = nn.Parameter(torch.tensor(1.0))

    def atoms(self) -> torch.Tensor:
        # context_atoms = F.normalize(self.context_atoms, dim=1)
        degradation_atoms = F.normalize(self.degradation_atoms, dim=1)
        return degradation_atoms

    def structural_alpha(
        self,
        alpha_soft: torch.Tensor,
        features: torch.Tensor,
        alpha_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """structural_alpha() sert à transformer les coefficients bruts du dictionnaire en coefficients utilisables avec une contrainte de sparsité."""
        if self.sparsity_mode == "softplus":
            l0_probability = torch.ones_like(alpha_soft)
            gate = torch.ones_like(alpha_soft)
            return alpha_soft, l0_probability, gate
        if self.sparsity_mode in {"sparsemax", "entmax15"}:
            probs = sparsemax(alpha_logits, dim=-1) if self.sparsity_mode == "sparsemax" else entmax15(alpha_logits, dim=-1)
            scale = F.softplus(self.alpha_scale_encoder(features)) + 1e-6
            gate = (probs > 1e-7).to(alpha_soft.dtype)
            return probs * scale, gate, gate
        if self.sparsity_mode == "topk":
            k = max(1, min(self.topk, alpha_soft.shape[-1]))
            top_idx = torch.topk(alpha_soft, k=k, dim=-1).indices
            gate = torch.zeros_like(alpha_soft).scatter(-1, top_idx, 1.0)
            alpha_hard = alpha_soft * gate
            alpha = alpha_hard.detach() - alpha_soft.detach() + alpha_soft
            return alpha, gate, gate
        if self.sparsity_mode == "hard_concrete":
            gate_logits = self.gate_encoder(features)
            if self.training:
                u = torch.rand_like(gate_logits).clamp_(1e-6, 1.0 - 1e-6)
                logistic_noise = torch.log(u) - torch.log1p(-u)
                s = torch.sigmoid((gate_logits + logistic_noise) / self.hard_concrete_temperature)
            else:
                s = torch.sigmoid(gate_logits)
            stretched = s * (self.hard_concrete_zeta - self.hard_concrete_gamma) + self.hard_concrete_gamma
            gate_soft = torch.clamp(stretched, 0.0, 1.0)
            gate_hard = (gate_soft > 0.5).to(alpha_soft.dtype)
            gate = gate_hard.detach() - gate_soft.detach() + gate_soft if self.training else gate_hard
            l0_probability = torch.sigmoid(
                gate_logits
                - self.hard_concrete_temperature
                * math.log(-self.hard_concrete_gamma / self.hard_concrete_zeta)
            )
            return alpha_soft * gate, l0_probability, gate
        raise ValueError(f"Unknown sparsity mode: {self.sparsity_mode}")

    def forward(self, z: torch.Tensor, context: torch.Tensor) -> dict[str, torch.Tensor]:
        # calculer alpha pour qu'on puisse faire \hat{z}t+1 = zt +Enc(zt,ct+1)*D
        # c'est la transition d'état markovienne par dictionnaire de direction d'usure.
        # beta = F.softplus(self.context_encoder(context))
        features = torch.cat([z, context], dim=-1)
        alpha_logits = self.degradation_encoder(features)
        alpha_soft = F.softplus(alpha_logits) # ce qui est négatif devient 0 sinon Id, et on a Classe infini en voisinage de 0 
        alpha, l0_probability, gate = self.structural_alpha(alpha_soft, features, alpha_logits)
        degradation_atoms = self.atoms()
        # z_context = beta @ context_atoms
        z_degradation = alpha @ degradation_atoms
        # z_hat = self.bias + z_context + z_degradation
        delta_usure = self.bias + z_degradation
        z_hat = z + delta_usure
        logits = torch.log(alpha + 1e-8) * F.softplus(self.logit_scale) + self.logit_bias
        return {
            "z_next_hat": z_hat,
            "z_hat": z_hat,
            "delta_usure": delta_usure,
            # "z_context": z_context,
            "z_degradation": z_degradation,
            "alpha": alpha,
            "alpha_logits": alpha_logits,
            "alpha_soft": alpha_soft,
            "l0_probability": l0_probability,
            "gate": gate,
            # "beta": beta,
            "logits": logits,
            # "context_atoms": context_atoms,
            "degradation_atoms": degradation_atoms,
            "sparsity_mode": self.sparsity_mode,
        }
