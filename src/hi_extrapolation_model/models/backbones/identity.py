
import torch
import torch.nn as nn


class IdentityBackbone(nn.Module):
    """
    Encodeur identité :
    retourne l'entrée inchangée.

    Input:
        x: [B, T, F]

    Output:
        x: [B, T, F]
    """
    def __init__(self, output_dim: int | None = None):
        super().__init__()
        self.output_dim = output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.output_dim is None:
            self.output_dim = x.shape[-1]
        return x