

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class GRUBackbone(nn.Module):
    """
    Backbone séquentiel :
    entrée  [B, T, D_in]
    sortie  [B, T, D_out]
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int = 2,
        dropout: float = 0.1,
        bidirectional: bool = False,
    ):
        super().__init__()

        gru_dropout = dropout if num_layers > 1 else 0.0

        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=gru_dropout,
            bidirectional=bidirectional,
        )

        self.bidirectional = bidirectional
        self.hidden_dim = hidden_dim
        self.output_dim = hidden_dim * (2 if bidirectional else 1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor,mask=None,h0=None) -> torch.Tensor:
        """
        x: [B, T, D]
        lengths: [B]
        mask : None (pas besoin mais doit etre la pour la géneralisation du code)
        """
        packed = pack_padded_sequence(
            x,
            lengths.cpu(),   # pack_padded_sequence demande explicitement lenght sur cpu askip
            batch_first=True,
            enforce_sorted=False,
        )

        packed_out, h_n = self.gru(packed, h0)

        out, _ = pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=x.size(1),
        )

        return out, h_n