





import torch
import torch.nn as nn


class MLPConcatRegressor(nn.Module):
    """
    Encodeur simple timestep-wise :
    [B, T, F] -> [B, T, D]
    """
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, state, context, mask=None) -> torch.Tensor:
        # Concatenate state and context along the feature dimension
        x = torch.cat([state, context], dim=-1)
        return self.net(x)


class MLPStateRegressor(nn.Module):
    """Timestep-wise MLP regressor using only the latent state."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, state, context=None, mask=None) -> torch.Tensor:
        if state is None:
            raise ValueError("MLPStateRegressor requires a latent state tensor.")
        return self.net(state)


class LinearConcatRegressor(nn.Module):
    """
    Regression timestep-wise minimale:
    [B, T, F] -> [B, T, O]
    """

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Linear(in_dim, out_dim)

    def forward(self, state, context, mask=None) -> torch.Tensor:
        # Concatenate state and context along the feature dimension
        x = torch.cat([state, context], dim=-1)
        return self.net(x)



# Additive head 
#   head:
#     name: additive
#     params:
#       state_dim: 60
#       context_dim: 18
#       hidden_dim: 32
#       out_dim: 1

class AdditiveHead(nn.Module):
    def __init__(self, state_dim: int, context_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.state_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim)
        )
        self.context_net = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, state, context, mask=None) -> torch.Tensor:
        state_out = self.state_net(state)
        context_out = self.context_net(context)
        return state_out + context_out


# Low rank bilinear head
#   head:
#     name: bilinear_low_rank
#     params:
#       state_dim: 60
#       context_dim: 18
#       rank: 16
#       out_dim: 1
#       include_linear_terms: true

class BilinearLowRankHead(nn.Module):
    def __init__(self, state_dim: int, context_dim: int, rank: int, out_dim: int, include_linear_terms: bool = True):
        super().__init__()
        self.state_proj = nn.Linear(state_dim, rank)
        self.context_proj = nn.Linear(context_dim, rank)
        self.output_proj = nn.Linear(rank, out_dim)
        self.include_linear_terms = include_linear_terms
        if include_linear_terms:
            self.state_linear = nn.Linear(state_dim, out_dim)
            self.context_linear = nn.Linear(context_dim, out_dim)

    def forward(self, state, context, mask=None) -> torch.Tensor:
        state_proj = self.state_proj(state)
        context_proj = self.context_proj(context)
        bilinear_out = self.output_proj(state_proj * context_proj)

        if self.include_linear_terms:
            linear_out = self.state_linear(state) + self.context_linear(context)
            return bilinear_out + linear_out
        else:
            return bilinear_out

# Context projector head
#   head:
#     name: context_projector
#     params:
#       state_dim: 60
#       context_dim: 18
#       projector_hidden_dim: 32
#       out_dim: 1

class ContextProjectorHead(nn.Module):
    def __init__(self, state_dim: int, context_dim: int, projector_hidden_dim: int, out_dim: int):
        super().__init__()
        self.context_projector = nn.Sequential(
            nn.Linear(context_dim, projector_hidden_dim),
            nn.ReLU(),
            nn.Linear(projector_hidden_dim, state_dim)
        )
        self.output_proj = nn.Linear(state_dim, out_dim)

    def forward(self, state, context, mask=None) -> torch.Tensor:
        projected_context = self.context_projector(context)
        combined = state + projected_context
        return self.output_proj(combined)


# Film Head
#   h = MLP_context(u)
#   gamma, beta = MLP_state(z_t)
#   ŷ = Linear(gamma * h + beta)

#   But : tester “l’état moteur module la fonction physique du contexte”.
#   head:
#     name: film
#     params:
#       state_dim: 60
#       context_dim: 18
#       hidden_dim: 32
#       out_dim: 1

class FilmHead(nn.Module):
    def __init__(self, state_dim: int, context_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.context_mlp = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.state_mlp = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2 * hidden_dim)  # Output gamma and beta
        )
        self.output_proj = nn.Linear(hidden_dim, out_dim)

    def forward(self, state, context, mask=None) -> torch.Tensor:
        h = self.context_mlp(context)
        gamma_beta = self.state_mlp(state)
        gamma, beta = torch.chunk(gamma_beta, 2, dim=-1)
        modulated_h = gamma * h + beta
        return self.output_proj(modulated_h)
