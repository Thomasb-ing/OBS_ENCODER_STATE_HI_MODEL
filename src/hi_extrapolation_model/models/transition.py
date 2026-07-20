import torch
import torch.nn as nn


class ResidualLatentTransition(nn.Module):
    def __init__(self, state_dim, context_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + context_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, state_dim)
        )
    def forward(self, z_t, c_next):
        delta = self.net(torch.cat([z_t, c_next], dim=-1))
        return z_t + delta


class HistoryLatentTransition(nn.Module):
    def __init__(self, input_state_dim, output_state_dim, context_dim, hidden_dim):
        super().__init__()
        self.output_state_dim = output_state_dim
        self.net = nn.Sequential(
            nn.Linear(input_state_dim + context_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_state_dim),
        )

    def forward(self, z_history, c_next):
        z_current = z_history[:, :self.output_state_dim]
        delta = self.net(torch.cat([z_history, c_next], dim=-1))
        return z_current + delta


def build_latent_history(z, tau):
    # z: [B, T, D]
    # windows: [B, T - tau, D, tau] avec unfold selon dim temporelle
    windows = z.unfold(dimension=1, size=tau, step=1)

    # on garde les fenêtres qui finissent à t, pour prédire t+1
    # windows initialement: [z_0..z_tau-1], [z_1..z_tau], ...
    windows = windows[:, :-1]  # [B, T - tau, D, tau]

    # mettre tau avant D : [B, T - tau, tau, D]
    windows = windows.permute(0, 1, 3, 2)

    # inverser pour avoir [z_t, z_t-1, ..., z_t-tau+1]
    windows = torch.flip(windows, dims=[2])

    # concat historique: [B, T - tau, tau * D]
    z_history = windows.reshape(z.size(0), z.size(1) - tau, tau * z.size(2))

    return z_history